import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from .multimodal_encoder.builder import build_vision_tower
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from .multihead_custom_attention import MultiheadCustomAttention
from .position_encodings import RotaryPositionEncoding3D, SinusoidalPosEmb

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.elu = nn.ELU()
        self.dropout = nn.Dropout(p=0.1)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
    
    def forward(self, x):
        x = self.fc1(x)
        x = self.elu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

class SelfAttention(nn.Module):
    def __init__(self, input_dim):
        super(SelfAttention, self).__init__()
        self.query = nn.Linear(input_dim, input_dim)
        self.key = nn.Linear(input_dim, input_dim)
        self.value = nn.Linear(input_dim, input_dim)
        self.softmax = nn.Softmax(dim=-1)
    
    def forward(self, x):
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / (Q.size(-1) ** 0.5)
        attention_weights = self.softmax(attention_scores)
        attention_output = torch.matmul(attention_weights, V)
        return attention_output
    
class CrossAttention(nn.Module):
    def __init__(self, embed_dim):
        super(CrossAttention, self).__init__()
        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)
        self.softmax = nn.Softmax(dim=-1)
    
    def forward(self, query, key_value):
        Q = self.query(query)
        K = self.key(key_value)
        V = self.value(key_value)
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / (Q.size(-1) ** 0.5)
        attention_weights = self.softmax(attention_scores)
        attention_output = torch.matmul(attention_weights, V)
        return attention_output


class VisionTrajectoryGenerator(nn.Module):

    def __init__(self, config):
        super(VisionTrajectoryGenerator, self).__init__()
        self.config = config
        config.hidden_dim = 2048
        config.feature_dim = 1024
        self.vision_tower = build_vision_tower(config, delay_load=False)
        for param in self.vision_tower.parameters():
            param.requires_grad = False
        self.vision_projector = MLP(1408, config.hidden_dim, config.feature_dim - 3)
        self.waypoint_query = nn.Parameter(torch.randn(7, config.feature_dim))
        self.waypoint_predictor = nn.Sequential(nn.Linear(1024, 256),
                                                     nn.ELU(),
                                                     nn.Dropout(0.1),
                                                     nn.Linear(256, 21))
        self.waypoints_loss_func = torch.nn.L1Loss()




        self.label_noise_scheduler = DDPMScheduler(
            num_train_timesteps=100,
            beta_schedule="scaled_linear",
            prediction_type="sample"
        )
        embedding_dim = 128
        self.embedding_dim = embedding_dim
        self.attention_layer = ParallelAttention(
                    num_layers=2,
                    d_model=embedding_dim, n_heads=8,
                    self_attention1=False, self_attention2=False,
                    cross_attention1=True, cross_attention2=False
                ).to(dtype=torch.bfloat16)
        
        self.time_emb = nn.Sequential(
                SinusoidalPosEmb(embedding_dim),
                nn.Linear(embedding_dim, embedding_dim * 2),
                nn.ReLU(),
                nn.Linear(embedding_dim * 2, embedding_dim)
            ).to(dtype=torch.bfloat16)
        self.relative_pe_layer = RotaryPositionEncoding3D(embedding_dim).to(dtype=torch.bfloat16)
        self.multi_modal_denoisoer = MultimodalDenoiser()
    def get_vision_tower(self):
        vision_tower = getattr(self, 'vision_tower', None)
        if type(vision_tower) is list:
            vision_tower = vision_tower[0]
        return vision_tower
    
    def forward(self, inputs, label=None, denosing=False):
        #import pdb; pdb.set_trace()
        if denosing: 
            return self.denosing(inputs, label)
        else:
            images = inputs['img'].to(device=self.waypoint_query.device, 
                                    dtype=self.waypoint_query.dtype)
            waypoints = inputs['target'].to(device=self.waypoint_query.device, 
                                            dtype=self.waypoint_query.dtype)
            
            #import pdb;pdb.set_trace()
            if label is not None:
                label = label.to(device=self.waypoint_query.device, dtype=self.waypoint_query.dtype)
            
            with torch.no_grad():
                vision_features = self.vision_tower(images)

            vision_features = self.vision_projector(vision_features)[:,1:]
            pooled_vision_features = F.avg_pool1d(vision_features.permute(0, 2, 1), 256, 1).squeeze(-1)
            combined_features = torch.cat((pooled_vision_features, waypoints), dim=1)

            pred_trajectory_points = self.waypoint_predictor(combined_features).view(-1, 7, 3)
            if label is None:
                return pred_trajectory_points
            #import pdb;pdb.set_trace()
            loss = self.waypoints_loss_func(label, pred_trajectory_points)
            
            return loss, pred_trajectory_points

    def denosing(self, inputs, label=None):
        images = inputs['img'].to(device=self.waypoint_query.device, 
                                  dtype=self.waypoint_query.dtype)
        waypoints = inputs['target'].to(device=self.waypoint_query.device, 
                                        dtype=self.waypoint_query.dtype)
        
        #import pdb;pdb.set_trace()
        if label is not None:
            label = label.to(device=self.waypoint_query.device, dtype=self.waypoint_query.dtype)
        
        with torch.no_grad():
            vision_features = self.vision_tower(images)

        vision_features = self.vision_projector(vision_features)[:,1:]
        pooled_vision_features = F.avg_pool1d(vision_features.permute(0, 2, 1), 256, 1).squeeze(-1)
        combined_features = torch.cat((pooled_vision_features, waypoints), dim=1)
        #import pdb;pdb.set_trace()
        noise = torch.randn(label.shape, device=label.device)
        # pooled_vision_features.shape torch.Size([128, 1021])
        # combined_features [128,1024]
        # vision_features [128,256,1021]
        timesteps = torch.randint(
            0,
            self.label_noise_scheduler.config.num_train_timesteps,
            (len(noise),), device=noise.device
        )
        label_noise = self.label_noise_scheduler.add_noise(
            label, noise[..., :3],
            timesteps
        ).to(dtype=torch.bfloat16) #label_noise.shape = [128,7,3]
        time_feats, time_pos = self.encode_denoising_timestep(timesteps)
        # time_feats [128,128]
        pred_trajectory_points = self.multi_modal_denoisoer(combined_features, label_noise, time_feats)
        #pred_trajectory_points = self.waypoint_predictor(combined_features).view(-1, 7, 3) # combined_features.shape torch.Size([128, 1024])
        if label is None:
            return pred_trajectory_points
        #import pdb;pdb.set_trace()
        loss = self.waypoints_loss_func(label, pred_trajectory_points)
        
        return loss, pred_trajectory_points
    
    
    def encode_denoising_timestep(self, timestep):
        """
        Compute denoising timestep features and positional embeddings.

        Args:
            - timestep: (B,)

        Returns:
            - time_feats: (B, 1, F)
            - time_pos: (B, 1, F, 2)
        """
        #import pdb;pdb.set_trace()
        timestep = timestep.to(dtype=torch.bfloat16)
        time_feats = self.time_emb(timestep)
        #.unsqueeze(1)  # (B, 1, F)
        time_pos = torch.zeros(len(timestep), 1, 3, device=timestep.device)
        time_pos = self.relative_pe_layer(time_pos)
        return time_feats, time_pos



class ParallelAttentionLayer(nn.Module):
    """Self-/Cross-attention between two sequences."""

    def __init__(self, d_model=256, dropout=0.1, n_heads=8, pre_norm=False,
                 self_attention1=True, self_attention2=True,
                 cross_attention1=True, cross_attention2=True,
                 apply_ffn=True,
                 slot_attention12=False, slot_attention21=False,
                 rotary_pe=False, use_adaln=False):
        """Initialize layers, d_model is the encoder dimension."""
        super().__init__()
        self.pre_norm = pre_norm
        self.self_attention1 = self_attention1
        self.self_attention2 = self_attention2
        self.cross_attention1 = cross_attention1
        self.cross_attention2 = cross_attention2
        self.apply_ffn = apply_ffn
        self.rotary_pe = rotary_pe

        # Self-attention for seq1
        if self.self_attention1:
            self.adaln_1 = None
            if use_adaln:
                self.adaln_1 = AdaLN(d_model)
            self.sa1 = MultiheadCustomAttention(
                d_model, n_heads, dropout=dropout
            )
            self.dropout_1 = nn.Dropout(dropout)
            self.norm_1 = nn.LayerNorm(d_model)

        # Self-attention for seq2
        if self.self_attention2:
            self.adaln_2 = None
            if use_adaln:
                self.adaln_2 = AdaLN(d_model)
            self.sa2 = MultiheadCustomAttention(
                d_model, n_heads, dropout=dropout
            )
            self.dropout_2 = nn.Dropout(dropout)
            self.norm_2 = nn.LayerNorm(d_model)

        # Cross attention from seq1 to seq2
        self.norm_12 = None
        if cross_attention1:
            self.adaln_12 = None
            if use_adaln:
                self.adaln_12 = AdaLN(d_model)
            self.cross_12 = MultiheadCustomAttention(
                d_model, n_heads, dropout=dropout,
                slot_competition=slot_attention12
            )
            self.dropout_12 = nn.Dropout(dropout)
            self.norm_12 = nn.LayerNorm(d_model)

        # Cross attention from seq2 to seq1
        self.norm_21 = None
        if cross_attention2:
            self.adaln_21 = None
            if use_adaln:
                self.adaln_21 = AdaLN(d_model)
            self.cross_21 = MultiheadCustomAttention(
                d_model, n_heads, dropout=dropout,
                slot_competition=slot_attention21
            )
            self.dropout_21 = nn.Dropout(dropout)
            self.norm_21 = nn.LayerNorm(d_model)

        # FFN-1
        if self_attention1 or cross_attention1:
            self.adaln_ff1 = None
            if use_adaln:
                self.adaln_ff1 = AdaLN(d_model)
            self.ffn_12 = nn.Sequential(
                nn.Linear(d_model, 4 * d_model),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(4 * d_model, d_model),
                nn.Dropout(dropout)
            )
            self.norm_122 = nn.LayerNorm(d_model)

        # FFN-2
        if self_attention2 or cross_attention2:
            self.adaln_ff2 = None
            if use_adaln:
                self.adaln_ff2 = AdaLN(d_model)
            self.ffn_21 = nn.Sequential(
                nn.Linear(d_model, 4 * d_model),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(4 * d_model, d_model),
                nn.Dropout(dropout)
            )
            self.norm_212 = nn.LayerNorm(d_model)

    def _norm(self, x, layer, normalize=True):
        if normalize and layer is not None:
            return layer(x)
        return x

    def with_pos_embed(self, tensor, pos=None):
        return tensor if pos is None else tensor + pos

    def _adaln(self, x, layer, ada_sgnl):
        if layer is not None and ada_sgnl is not None:
            return layer(x, ada_sgnl)
        return x

    def forward(self, seq1, seq1_key_padding_mask, seq2,
                seq2_key_padding_mask,
                seq1_pos=None, seq2_pos=None,
                seq1_sem_pos=None, seq2_sem_pos=None,
                ada_sgnl=None):
        """Forward pass, seq1 (B, S1, F), seq2 (B, S2, F)."""
        rot_args = {}

        # Create key, query, value for seq1, seq2
        q1 = k1 = v1 = self._norm(seq1, self.norm_12, self.pre_norm)
        q2 = k2 = v2 = self._norm(seq2, self.norm_21, self.pre_norm)
        if not self.rotary_pe:
            q1 = k1 = self.with_pos_embed(seq1, seq1_pos)
            q2 = k2 = self.with_pos_embed(seq2, seq2_pos)
        q1 = self.with_pos_embed(q1, seq1_sem_pos)
        k1 = self.with_pos_embed(k1, seq1_sem_pos)
        q2 = self.with_pos_embed(q2, seq2_sem_pos)
        k2 = self.with_pos_embed(k2, seq2_sem_pos)

        # Cross-attention from seq1 to seq2
        if self.cross_attention1:
            if self.rotary_pe:
                rot_args['rotary_pe'] = (seq1_pos, seq2_pos)
            seq1b = self.cross_12(
                query=self._adaln(q1, self.adaln_12, ada_sgnl).transpose(0, 1),
                key=k2.transpose(0, 1),
                value=v2.transpose(0, 1),
                attn_mask=None,
                key_padding_mask=seq2_key_padding_mask,  # (B, S2)
                **rot_args
            )[0].transpose(0, 1)
            seq1 = seq1 + self.dropout_12(seq1b)
            seq1 = self._norm(seq1, self.norm_12, not self.pre_norm)

        # Cross-attention from seq2 to seq1
        if self.cross_attention2:
            if self.rotary_pe:
                rot_args['rotary_pe'] = (seq2_pos, seq1_pos)
            seq2b = self.cross_21(
                query=self._adaln(q2, self.adaln_21, ada_sgnl).transpose(0, 1),
                key=k1.transpose(0, 1),
                value=v1.transpose(0, 1),
                attn_mask=None,
                key_padding_mask=seq1_key_padding_mask,  # (B, S1)
                **rot_args
            )[0].transpose(0, 1)
            seq2 = seq2 + self.dropout_21(seq2b)
            seq2 = self._norm(seq2, self.norm_21, not self.pre_norm)

        # Self-attention for seq1
        if self.self_attention1:
            q1 = k1 = v1 = self._norm(seq1, self.norm_1, self.pre_norm)
            if self.rotary_pe:
                rot_args['rotary_pe'] = (seq1_pos, seq1_pos)
            else:
                q1 = k1 = self.with_pos_embed(seq1, seq1_pos)
            q1 = self.with_pos_embed(q1, seq1_sem_pos)
            k1 = self.with_pos_embed(k1, seq1_sem_pos)
            seq1b = self.sa1(
                query=self._adaln(q1, self.adaln_1, ada_sgnl).transpose(0, 1),
                key=self._adaln(k1, self.adaln_1, ada_sgnl).transpose(0, 1),
                value=self._adaln(v1, self.adaln_1, ada_sgnl).transpose(0, 1),
                attn_mask=None,
                key_padding_mask=seq1_key_padding_mask,  # (B, S1)
                **rot_args
            )[0].transpose(0, 1)
            seq1 = seq1 + self.dropout_1(seq1b)
            seq1 = self._norm(seq1, self.norm_1, not self.pre_norm)

        # Self-attention for seq2
        if self.self_attention2:
            q2 = k2 = v2 = self._norm(seq2, self.norm_2, self.pre_norm)
            if self.rotary_pe:
                rot_args['rotary_pe'] = (seq2_pos, seq2_pos)
            else:
                q2 = k2 = self.with_pos_embed(seq2, seq2_pos)
            q2 = self.with_pos_embed(q2, seq2_sem_pos)
            k2 = self.with_pos_embed(k2, seq2_sem_pos)
            seq2b = self.sa2(
                query=self._adaln(q2, self.adaln_2, ada_sgnl).transpose(0, 1),
                key=self._adaln(k2, self.adaln_2, ada_sgnl).transpose(0, 1),
                value=self._adaln(v2, self.adaln_2, ada_sgnl).transpose(0, 1),
                attn_mask=None,
                key_padding_mask=seq2_key_padding_mask,  # (B, S2)
                **rot_args
            )[0].transpose(0, 1)
            seq2 = seq2 + self.dropout_2(seq2b)
            seq2 = self._norm(seq2, self.norm_2, not self.pre_norm)

        # FFN-1
        if (self.self_attention1 or self.cross_attention1) and self.apply_ffn:
            seq1 = self._norm(seq1, self.norm_122, self.pre_norm)
            seq1 = self._adaln(seq1, self.adaln_ff1, ada_sgnl)
            seq1 = seq1 + self.ffn_12(seq1)
            seq1 = self._norm(seq1, self.norm_122, not self.pre_norm)

        # FFN-2
        if (self.self_attention2 or self.cross_attention2) and self.apply_ffn:
            seq2 = self._norm(seq2, self.norm_212, self.pre_norm)
            seq2 = self._adaln(seq2, self.adaln_ff2, ada_sgnl)
            seq2 = seq2 + self.ffn_21(seq2)
            seq2 = self._norm(seq2, self.norm_212, not self.pre_norm)

        return seq1, seq2


class ParallelAttention(nn.Module):
    """Self-/Cross-attention between two sequences."""

    def __init__(self, num_layers=1,
                 d_model=256, dropout=0.1, n_heads=8, pre_norm=False,
                 self_attention1=True, self_attention2=True,
                 cross_attention1=True, cross_attention2=True,
                 apply_ffn=True,
                 slot_attention12=False, slot_attention21=False,
                 rotary_pe=False, use_adaln=False):
        super().__init__()
        self.layers = nn.ModuleList()
        self.update_seq1 = self_attention1 or cross_attention1
        self.update_seq2 = self_attention2 or cross_attention2
        for _ in range(num_layers):
            self.layers.append(ParallelAttentionLayer(
                d_model=d_model,
                dropout=dropout,
                n_heads=n_heads,
                pre_norm=pre_norm,
                self_attention1=self_attention1,
                self_attention2=self_attention2,
                cross_attention1=cross_attention1,
                cross_attention2=cross_attention2,
                apply_ffn=apply_ffn,
                slot_attention12=slot_attention12,
                slot_attention21=slot_attention21,
                rotary_pe=rotary_pe,
                use_adaln=use_adaln
            ))

    def forward(self, seq1, seq1_key_padding_mask, seq2,
                seq2_key_padding_mask,
                seq1_pos=None, seq2_pos=None,
                seq1_sem_pos=None, seq2_sem_pos=None,
                ada_sgnl=None):
        """Forward pass, seq1 (B, S1, F), seq2 (B, S2, F)."""
        for layer in self.layers:
            seq1_, seq2_ = layer(
                seq1=seq1, seq1_key_padding_mask=seq1_key_padding_mask,
                seq2=seq2, seq2_key_padding_mask=seq2_key_padding_mask,
                seq1_pos=seq1_pos, seq2_pos=seq2_pos,
                seq1_sem_pos=seq1_sem_pos, seq2_sem_pos=seq2_sem_pos,
                ada_sgnl=ada_sgnl
            )
            if self.update_seq1:
                seq1 = seq1_
            if self.update_seq2:
                seq2 = seq2_
        return seq1, seq2
    
class AdaLN(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.modulation = nn.Sequential(
             nn.SiLU(), nn.Linear(embedding_dim, 2 * embedding_dim, bias=True)
        )
        nn.init.constant_(self.modulation[-1].weight, 0)
        nn.init.constant_(self.modulation[-1].bias, 0)

    def forward(self, x, t):
        """
        Args:
            x: A tensor of shape (B, N, C)
            t: A tensor of shape (B, C)
        """
        scale, shift = self.modulation(t).chunk(2, dim=-1)  # (B, C), (B, C)
        x = x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        return x  # (B, N, C)



class MultimodalDenoiser(nn.Module):
    def __init__(self, combined_feat_dim=1024, time_feat_dim=128, label_dim=3, embed_dim=128, num_heads=4, num_layers=3):
        super().__init__()
        
        # 输入投影层
        self.combined_features_proj = nn.Linear(combined_feat_dim, embed_dim)
        self.time_feats_proj = nn.Linear(time_feat_dim, embed_dim)
        
        # 位置编码 (假设label_noise的序列长度为7)
        self.position_embed = nn.Parameter(torch.zeros(1, 7, embed_dim))
        self.label_proj = nn.Linear(3, embed_dim)
        # Cross-Attention解码器层
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=0.1,
            activation='gelu',
            batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
        # 输出预测层
        self.output_proj = nn.Linear(embed_dim, label_dim)
        
        # 初始化
        self._reset_parameters()

    def _reset_parameters(self):
        # 位置编码初始化
        nn.init.normal_(self.position_embed, std=0.02)
        # 投影层初始化
        nn.init.xavier_uniform_(self.combined_features_proj.weight)
        nn.init.xavier_uniform_(self.time_feats_proj.weight)

    def forward(self,combined_features, label_noise,  time_feats):
        """
        Inputs:
            label_noise: [batch_size, seq_len=7, label_dim=3]
            combined_features: [batch_size, combined_feat_dim=1024]
            time_feats: [batch_size, time_feat_dim=128]
        
        Output:
            label_output: [batch_size, seq_len=7, label_dim=3]
        """
        batch_size = label_noise.size(0)
        
        # 1. 对输入特征进行投影
        # 投影到统一的嵌入空间
        combined_embed = self.combined_features_proj(combined_features)  # [batch_size, embed_dim]
        time_embed = self.time_feats_proj(time_feats)  # [batch_size, embed_dim]
        
        # 2. 融合模态特征并创建上下文向量
        context_vector = combined_embed + time_embed  # [batch_size, embed_dim]
        
        # 3. 准备解码器输入：label_noise (添加位置编码)
        decoder_input = label_noise  # 初始使用noise标签
        
        # 如果需要，可以将label_noise先投影到嵌入空间:
        # decoder_input = self.label_proj(decoder_input)
        decoder_input = self.label_proj(label_noise)
        decoder_input = decoder_input + self.position_embed  # [batch_size, 7, embed_dim]
        
        # 4. 扩展上下文向量以匹配序列长度
        context_vector = context_vector.unsqueeze(1)  # [batch_size, 1, embed_dim]
        context_vector = context_vector.expand(-1, 7, -1)  # [batch_size, 7, embed_dim]
        
        # 5. Cross-Attention多模态融合
        # 使用Transformer解码器，其中label_noise是query，融合特征是key/value
        fused_output = self.transformer_decoder(
            tgt=decoder_input,
            memory=context_vector
        )  # [batch_size, 7, embed_dim]
        
        # 6. 输出预测层
        label_output = self.output_proj(fused_output)  # [batch_size, 7, 3]
        
        return label_output