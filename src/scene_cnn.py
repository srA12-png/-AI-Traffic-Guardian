"""Experimental independent scene scorer. Never assigns participants or dispatches."""
from collections import deque
from pathlib import Path
import cv2
import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image


class SceneCNN:
    def __init__(self, checkpoint, threshold, device='cuda'):
        self.device=device
        self.threshold=float(threshold)
        self.model=models.resnet18(weights=None)
        self.model.fc=nn.Sequential(nn.Dropout(.3), nn.Linear(512,2))
        state=torch.load(Path(checkpoint),map_location=device,weights_only=True)
        if state['classes'] != ['NORMAL_TRAFFIC','ACCIDENT']:
            raise ValueError('Unexpected scene model schema')
        self.model.load_state_dict(state['state_dict'])
        self.model.to(device).eval()
        self.transform=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),
            transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
        self.reset()

    def reset(self):
        self.history=deque(maxlen=3)

    @torch.inference_mode()
    def predict(self, frame, timestamp):
        image=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
        x=self.transform(image).unsqueeze(0).to(self.device)
        probability=float(self.model(x).softmax(1)[0,1])
        self.history.append((float(timestamp),probability))
        sustained=(len(self.history)==3 and self.history[-1][0]-self.history[0][0]<=1.1
                   and all(p>=self.threshold for _,p in self.history))
        return dict(timestamp=float(timestamp),accident_probability=probability,
                    sustained_scene_candidate=sustained,localized=False,
                    vehicles_involved=None,confirmed_accident=False)
