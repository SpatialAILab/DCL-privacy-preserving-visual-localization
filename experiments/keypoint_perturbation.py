import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

class KeypointPerturbationNetwork(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(KeypointPerturbationNetwork, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        return x

# 예시 사용법
# keypoints: (N, 2) 크기의 텐서, 여기서 N은 keypoint의 수이고, 각 keypoint는 (x, y) 좌표로 표현됩니다.
# perturbation을 생성하려는 경우 output_dim은 입력과 동일하게 설정합니다.

def generate_perturbations(keypoints, hidden_dim=64):
    N, input_dim = keypoints.shape
    output_dim = input_dim

    # 네트워크 초기화
    model = KeypointPerturbationNetwork(input_dim, hidden_dim, output_dim)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()  # 예시 목적을 위해 사용

    # keypoints를 텐서로 변환
    keypoints = torch.tensor(keypoints, dtype=torch.float32)

    # 네트워크 출력 (perturbations 생성)
    perturbations = model(keypoints)

    # 예시 학습 루프 (단순히 네트워크 훈련을 보여주기 위함)
    num_epochs = 100
    for epoch in range(num_epochs):
        optimizer.zero_grad()
        output = model(keypoints)
        loss = criterion(output, keypoints)  # 예시로, 원래 keypoints와의 차이를 최소화하도록 설정
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0:
            print(f"Epoch [{epoch}/{num_epochs}], Loss: {loss.item():.4f}")

    return perturbations

# 예시 keypoints 데이터
keypoints = np.array([[10, 20], [30, 40], [50, 60]])
perturbations = generate_perturbations(keypoints)
print("Generated perturbations:", perturbations)