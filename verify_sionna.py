# Sionna 环境验证:导入 + GPU + 一个链路级仿真
import torch
import sionna
from sionna.phy.mapping import Mapper, Demapper, BinarySource
from sionna.phy.channel import AWGN

print("=" * 50)
print("Sionna 版本:", sionna.__version__)
print("PyTorch 版本:", torch.__version__)
print("CUDA 可用:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0))
print("=" * 50)

device = "cuda"
batch, n_bits = 64, 1024
bits = BinarySource()([batch, n_bits]).to(device)
mapper = Mapper("qam", 4).to(device)          # 16-QAM
demapper = Demapper("app", "qam", 4).to(device)
channel = AWGN().to(device)

x = mapper(bits)
no = torch.tensor(0.1, device=device)
y = channel(x, no)
llr = demapper(y, no)
ber = ((llr > 0).float() != bits).float().mean()

print(f"仿真设备:      {x.device}")
print(f"误比特率 BER:  {ber.item():.4f}")
print("=" * 50)
print("验证通过:Sionna 已就绪,GPU 加速正常!")
