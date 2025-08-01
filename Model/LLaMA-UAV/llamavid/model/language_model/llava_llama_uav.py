#    Copyright 2023 Haotian Liu
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.nn import CrossEntropyLoss
import torch.nn.functional as F

from transformers import AutoConfig, AutoModelForCausalLM, LlamaConfig

from llamavid.model.llamavid_arch import LLaMAVIDMetaModel, LLaMAVIDMetaForCausalLM
from llamavid.model.language_model.llama_uav import LlamaUAVModel, LlamaUAVForCausalLM, CausalLMOutputWithPastUAV, CausalLMOutputWithPastUAVMulLoss

from llamavid.constants import WAYPOINT_LABEL_TOKEN
import copy
import logging
import math
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(message)s',
    handlers=[
        logging.FileHandler('app.log'),   # 文件处理器
        logging.StreamHandler()           # 控制台处理器
    ]
)
class LlavaConfig(LlamaConfig):
    model_type = "llava"

class LlavaAttLlamaModel(LLaMAVIDMetaModel, LlamaUAVModel):
    config_class = LlavaConfig

    def __init__(self, config: LlamaConfig):
        super(LlavaAttLlamaModel, self).__init__(config)
 
        
class CosineDirectionLoss(nn.Module):
    def __init__(self):
        super(CosineDirectionLoss, self).__init__()
    
    def forward(self, vec1, vec2):
        cosine_sim = F.cosine_similarity(vec1, vec2, dim=-1)
        loss = 1 - cosine_sim
        return loss.mean()
    

class LlavaLlamaAttForCausalLM(LlamaUAVForCausalLM, LLaMAVIDMetaForCausalLM):
    config_class = LlavaConfig
    def __init__(self, config, **model_args):
        super(LlamaUAVForCausalLM, self).__init__(config)
        self.model = LlavaAttLlamaModel(config)
        self.use_angle_and_norm_loss = model_args.get('use_angle_and_norm_loss', True)
        # self.
        # TODO: set LLaMAVIDMetaForCausalLM config
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        
        self.waypoint_emb = nn.Embedding(1, config.hidden_size)
        self.waypoints_fc = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size // 2),
            nn.ReLU(),
            nn.Linear(config.hidden_size // 2, 64),
        )
        self.waypoints_output = nn.Linear(64, 4)
        
        self.history_preprocessor = nn.Sequential(
            nn.Linear(3, 4096 // 2),
            nn.ReLU(),
            nn.Linear(4096 // 2, 4096),
        )
        
        self.waypoints_loss_func = torch.nn.L1Loss()
        self.angle_loss_func = CosineDirectionLoss()
        self.waypoint_loss_scale = 1.0
        self.special_token_dict = None

        # Initialize weights and apply final processing
        self.post_init()
        #self.ref_model = copy.deepcopy(self.model)
        #self.ref_model.eval()
        self.KL_criterion = nn.KLDivLoss(reduction='sum')



    def exponential_coeff(self, step, initial_coeff=1.0, final_coeff=0.01, total_steps=3274, gamma=0.95):
        t = min(step, total_steps)
        return final_coeff + (initial_coeff - final_coeff) * (gamma ** t)
    def reward_function(self, predicted_waypoints, gt_waypoints):
        #mse = (predicted_waypoints - gt_waypoints) ** 2
        #mse = F.cosine_similarity(predicted_waypoints.unsqueeze(0), gt_waypoints.unsqueeze(0), dim=1)
        mse = 1 / (torch.norm(predicted_waypoints - gt_waypoints, dim=-1) + 1e-6)
        '''mse_mean = mse.mean()
        
        #mse_mean = mse / predicted_waypoints.shape[0]
        mse = (mse-mse_mean).sum(dim=-1)
        var = predicted_waypoints.std(dim=-1)
        reward = mse / (var + 1e-6)'''
        #reward = mse
        reward = 2 * torch.sigmoid(mse) - 1


        #return torch.sigmoid(reward)
        if reward < 0:
            reward = 0
        if reward >1: 
            reward = 1
        return reward
    def reward_function_v2(self, predicted_waypoints, gt_waypoints):
        #mse = (predicted_waypoints - gt_waypoints) ** 2
        #mse = F.cosine_similarity(predicted_waypoints, gt_waypoints, dim=-1)
        '''if step < 300:
            gama = 0.1
        else:
            gama = 0.50'''
        mse = 1 / (torch.norm(predicted_waypoints - gt_waypoints,dim=-1) + 1e-6)
        #mse_mean = mse.mean()
        
        #mse_mean = mse / predicted_waypoints.shape[0]
        #mse = (mse-mse_mean).sum(dim=-1)
        #var = predicted_waypoints.std(dim=-1)
        #reward = mse / (var + 1e-6)
        reward = mse.mean()
        logging.info(f'mse: {mse}')

        #reward = 2 * torch.sigmoid(reward) -1 
        #reward = mse.mean()

        #return torch.sigmoid(reward)
        '''if reward < 0:
            reward = 0
        if reward >1: 
            reward = 1'''
        #if reward >1:
        #    reward = 1
        return reward
    def get_special_token_id(self, special_token_dict):
        self.special_token_dict = special_token_dict
        
    def get_model(self):
        return self.model
    
    def forward_waypoint(self, hidden_states):
        bs, hidden_size = hidden_states.size()
        waypoints_feature = self.waypoints_fc(hidden_states.reshape(-1, hidden_size))
        
        predicted_waypoints = self.waypoints_output(waypoints_feature)
        return predicted_waypoints

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        images: Optional[torch.FloatTensor] = None,
        prompts: Optional[List[str]] = None,
        waypoints: Optional[torch.FloatTensor] = None,
        orientations: Optional[torch.FloatTensor] = None,
        ends: Optional[torch.FloatTensor] = None,
        is_helps: Optional[torch.FloatTensor] = None,
        historys: Optional[torch.FloatTensor] = None,
        return_dict: Optional[bool] = None,
        return_waypoints: Optional[bool] = False,
        use_custom_loss: Optional[bool] = False,
        use_scale_waypoint_loss: Optional[bool] = False,
        method: Optional[List[str]] = None,
    ):
        if method == 'ours':
            return self.forward_ours(
                input_ids=input_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                images=images,
                prompts=prompts,
                waypoints=waypoints,
                orientations=orientations,
                historys=historys,
                return_dict=return_dict,
                return_waypoints=return_waypoints,
            )
        else: 
            return self.forward_baseline(
                input_ids=input_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                images=images,
                prompts=prompts,
                waypoints=waypoints,
                orientations=orientations,
                historys=historys,
                return_dict=return_dict,
                return_waypoints=return_waypoints,
            )

    def forward_baseline(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        images: Optional[torch.FloatTensor] = None,
        prompts: Optional[List[str]] = None,
        waypoints: Optional[torch.FloatTensor] = None,
        orientations: Optional[torch.FloatTensor] = None,
        historys: Optional[torch.FloatTensor] = None,
        return_dict: Optional[bool] = None,
        return_waypoints: Optional[bool] = False,
    ) -> Union[Tuple, CausalLMOutputWithPastUAV]:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if not self.training:
            if images[0].device != self.device:
                if type(images) is not list:
                    images = images.to(device=self.device)
                else:
                    images = [image.to(device=self.device) for image in images]
            if input_ids.device != self.device:
                input_ids = input_ids.to(device=self.device)
            if attention_mask.device != self.device:
                attention_mask = attention_mask.to(device=self.device)
            if labels.device != self.device:
                labels = labels.to(device=self.device)
                
        # import ipdb; ipdb.set_trace()
        if type(images) is not list:
            images = images.to(dtype=self.dtype)
        else:
            images = [image.to(dtype=self.dtype) for image in images]
        
        history_embeds = []
        
        for idx in range(len(historys)):
            history = historys[idx]
            info = history.view(-1, 3)
            history_embed = self.history_preprocessor(info)
            history_embeds.append(history_embed)
            
        input_ids, attention_mask, past_key_values, inputs_embeds, labels = self.prepare_inputs_labels_for_multimodal(input_ids, attention_mask, past_key_values, labels, images, prompts=prompts, historys=history_embeds, special_token_dict=self.special_token_dict)
        inputs_embeds = inputs_embeds.to(dtype=self.waypoint_emb.weight.dtype)
        inputs_embeds[labels == WAYPOINT_LABEL_TOKEN] = self.waypoint_emb.weight
        
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict
        )
        hidden_states = outputs[0]
        waypoints_feat = hidden_states[labels == WAYPOINT_LABEL_TOKEN] 
            
        '''all_waypoints_feat = self.forward_waypoint(hidden_states.squeeze(0))
        divide_point = torch.where(labels == WAYPOINT_LABEL_TOKEN)
        a = all_waypoints_feat[divide_point[1], :]
        b = all_waypoints_feat[divide_point[1]-1, :]

        history_waypoints_feat = all_waypoints_feat[:divide_point[1], :]
        value = 0
        for i in range(history_waypoints_feat.shape[0]):
            value += torch.log(torch.tensor(i) + 2) / (torch.norm(history_waypoints_feat[i] - waypoints, dim=-1) + 1e-6)'''
            
        predicted_waypoints = self.forward_waypoint(waypoints_feat)
        
        if waypoints is None and return_waypoints:
            return predicted_waypoints
        
        loss = None
        
        assert len(torch.where(labels == WAYPOINT_LABEL_TOKEN)[0]) == waypoints.shape[0]
        if waypoints is not None:
            if self.use_angle_and_norm_loss:
                waypoint_loss = self.waypoint_loss_scale * self.waypoints_loss_func(predicted_waypoints[:, 3], waypoints[:, 3])
                angle_loss = self.waypoint_loss_scale * self.angle_loss_func(predicted_waypoints[:, :3], waypoints[:, :3])
                loss = waypoint_loss + angle_loss
            else:
                loss = self.waypoint_loss_scale * self.waypoints_loss_func(predicted_waypoints, waypoints) 
        
        if return_waypoints:
            return loss, predicted_waypoints
        
        if not return_dict:
            output = (waypoints_feat,) + outputs[1:]
            return (loss,) + output if loss is not None else output
        
        return CausalLMOutputWithPastUAVMulLoss(
            loss=loss,
        )
    def forward_ours(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        images: Optional[torch.FloatTensor] = None,
        prompts: Optional[List[str]] = None,
        waypoints: Optional[torch.FloatTensor] = None,
        orientations: Optional[torch.FloatTensor] = None,
        historys: Optional[torch.FloatTensor] = None,
        return_dict: Optional[bool] = None,
        return_waypoints: Optional[bool] = False,
    ) -> Union[Tuple, CausalLMOutputWithPastUAV]:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if not self.training:
            if images[0].device != self.device:
                if type(images) is not list:
                    images = images.to(device=self.device)
                else:
                    images = [image.to(device=self.device) for image in images]
            if input_ids.device != self.device:
                input_ids = input_ids.to(device=self.device)
            if attention_mask.device != self.device:
                attention_mask = attention_mask.to(device=self.device)
            if labels.device != self.device:
                labels = labels.to(device=self.device)
                
        # import ipdb; ipdb.set_trace()
        if type(images) is not list:
            images = images.to(dtype=self.dtype)
        else:
            images = [image.to(dtype=self.dtype) for image in images]
        
        history_embeds = []
        
        for idx in range(len(historys)):
            history = historys[idx]
            info = history.view(-1, 3)
            history_embed = self.history_preprocessor(info)
            history_embeds.append(history_embed)
            
        input_ids, attention_mask, past_key_values, inputs_embeds, labels = self.prepare_inputs_labels_for_multimodal(input_ids, attention_mask, past_key_values, labels, images, prompts=prompts, historys=history_embeds, special_token_dict=self.special_token_dict)
        inputs_embeds = inputs_embeds.to(dtype=self.waypoint_emb.weight.dtype)
        inputs_embeds[labels == WAYPOINT_LABEL_TOKEN] = self.waypoint_emb.weight
        
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict
        )        

        hidden_states = outputs[0]
        waypoints_feat = hidden_states[labels == WAYPOINT_LABEL_TOKEN]     
        predicted_waypoints = self.forward_waypoint(waypoints_feat)
        

        all_waypoints_feat = self.forward_waypoint(hidden_states.squeeze(0))
        divide_point = torch.where(labels == WAYPOINT_LABEL_TOKEN)
        a = all_waypoints_feat[divide_point[1], :]
        b = all_waypoints_feat[divide_point[1]+1, :]

        history_waypoints_feat = all_waypoints_feat[:divide_point[1], :]
        value_reward = 0
        for i in range(history_waypoints_feat.shape[0]):
            if i >=1: 
                value1 = 1 / torch.norm(history_waypoints_feat[i] - waypoints, dim=-1)
                value2 = 1 / torch.norm(history_waypoints_feat[i-1] - waypoints, dim=-1)
                value_reward += torch.log(torch.tensor(i) + 2) * (value1 - value2)
            else:
                pass
            #value += torch.log(torch.tensor(i) + 2) / (torch.norm(history_waypoints_feat[i+1] - waypoints, dim=-1) + 1e-6)

        value_reward = value_reward / i 
        if waypoints is None and return_waypoints:
            return predicted_waypoints
        loss = None
        
        assert len(torch.where(labels == WAYPOINT_LABEL_TOKEN)[0]) == waypoints.shape[0]
        if waypoints is not None:
            #if self.use_angle_and_norm_loss:
            if False:
                waypoint_reward = self.reward_function(predicted_waypoints[:, 3], waypoints[:, 3]) * (self.waypoints_loss_func(predicted_waypoints[:, 3], waypoints[:, 3]))
                angle_reward = self.reward_function_v2(predicted_waypoints[:, :3], waypoints[:, :3]) * (self.angle_loss_func(predicted_waypoints[:, :3], waypoints[:, :3]))  

                #waypoint_loss = self.waypoint_loss_scale * self.waypoints_loss_func(predicted_waypoints[:, 3], waypoints[:, 3])
                #angle_loss = self.waypoint_loss_scale * self.angle_loss_func(predicted_waypoints[:, :3], waypoints[:, :3])
                coeff = self.exponential_coeff(step)
                loss_waypoints = torch.exp(predicted_waypoints[:, 3] - predicted_waypoints[:, 3].detach()) *( waypoint_reward )
                loss_angle = torch.exp(predicted_waypoints[:, :3] - predicted_waypoints[:, :3].detach()) * ( angle_reward )
                #loss = waypoint_reward * 0.0001 +  angle_reward * 100
                loss_waypoints = loss_waypoints.sum(dim=-1)
                loss_angle = loss_angle.mean()
                
                                    
                #loss = -(loss_waypoints.sum(dim=-1)  +  loss_angle.sum(dim=-1).sum(dim=-1))# + KL_loss
                loss = -(loss_waypoints + loss_angle) #+ 0.001 * l2_reg

                print('reward_waypoints:', loss_waypoints)
                print('reward_angle:', loss_angle)
                #print(KL_loss)                
                print('oringnal waypoints loss:', self.waypoints_loss_func(predicted_waypoints[:, 3], waypoints[:, 3]))
                print('oringnal angle loss:', self.angle_loss_func(predicted_waypoints[:, :3], waypoints[:, :3]))
            else:
                reward =  self.reward_function_v2(predicted_waypoints, waypoints) 
                loss = torch.exp(predicted_waypoints - predicted_waypoints.detach()) * reward
                loss = - loss.mean() -  value_reward#- 0.01 * value
                logging.info(f'reward: {reward}')
                logging.info(f'value_reward: {value_reward}')
                logging.info(f'loss: {self.angle_loss_func(predicted_waypoints, waypoints)}')  # 替换为实际损失计算
                #print('wei bian yi test')
                #print('reward:', reward)
                #print('loss:', self.angle_loss_func(predicted_waypoints, waypoints))

        ###
        if return_waypoints:
            return loss, predicted_waypoints
        
        if not return_dict:
            output = (waypoints_feat,) + outputs[1:]
            return (loss,) + output if loss is not None else output
        
        return CausalLMOutputWithPastUAVMulLoss(
            loss=loss,
        )

    def prepare_inputs_for_generation(
        self, input_ids, past_key_values=None, attention_mask=None, inputs_embeds=None, **kwargs
    ):
        if past_key_values:
            input_ids = input_ids[:, -1:]

        # if `inputs_embeds` are passed, we only want to use them in the 1st generation step
        if inputs_embeds is not None and past_key_values is None:
            model_inputs = {"inputs_embeds": inputs_embeds}
        else:
            model_inputs = {"input_ids": input_ids}

        model_inputs.update(
            {
                "past_key_values": past_key_values,
                "use_cache": kwargs.get("use_cache"),
                "attention_mask": attention_mask,
                "images": kwargs.get("images", None),
            }
        )
        return model_inputs

AutoConfig.register("llava", LlavaConfig)
AutoModelForCausalLM.register(LlavaConfig, LlavaLlamaAttForCausalLM)
