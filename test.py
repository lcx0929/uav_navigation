import torch
import json 
'''def reward_function(predicted_waypoints, gt_waypoints):
    mse = (predicted_waypoints - gt_waypoints) ** 2
    mse = mse.sum(dim=-1).sum(dim=-1)  # sum over all dimensions except the batch dimension
    var = predicted_waypoints.var(dim=-1)
    reward = -mse / (var + 1e-6)
    return reward

predicted_waypoints = torch.randn(4,4)
waypoints = torch.randn(4,4)
#waypoint_reward = reward_function(predicted_waypoints[:, 3], waypoints[:, 3])
angle_reward = reward_function(predicted_waypoints[:, :3], waypoints[:, :3])
'''
JSON = json.load(open('/media/lcx/新加卷/traveluav/dataset/dataset/BattlefieldKitDesert/4a7b4c43-a11f-425e-a2e3-dee197f0ddc0/merged_data.json', "r"))
a= 0