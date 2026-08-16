import torch
import torch.optim as optim
from dataset import UniversalRestorationDataset
from models import LayerWiseNAFNet
from utils import CombinedLoss

def debug():
    device = torch.device('cpu')
    model = LayerWiseNAFNet(
        in_c=1, out_c=1, width=48,
        middle_blk_num=2,
        enc_blk_nums=[2, 2, 2, 2],
        dec_blk_nums=[2, 2, 2, 2]
    ).to(device)
    
    # Fake dataset batch just to test the model
    # Simulating the SR case where clean is 256 and degraded is 128
    x = torch.rand(8, 1, 128, 128, device=device)
    y = torch.rand(8, 1, 256, 256, device=device)
    
    criterion = CombinedLoss(alpha=0.05, beta=0.05).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    scaler = None
    
    for i in range(10):
        optimizer.zero_grad()
        out = model(x)
            
        if torch.isnan(out).any():
            print(f"Step {i}: Model output has NaN!")
            break
            
        loss = criterion(out.float(), y.float())
        
        if torch.isnan(loss):
            print(f"Step {i}: Loss is NaN!")
            break
            
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        # Check if gradients have NaN
        has_nan_grad = False
        for name, param in model.named_parameters():
            if param.grad is not None and torch.isnan(param.grad).any():
                print(f"Step {i}: Gradient of {name} has NaN!")
                has_nan_grad = True
                break
                
        optimizer.step()
        
        # Check if weights have NaN
        has_nan_weight = False
        for name, param in model.named_parameters():
            if torch.isnan(param).any():
                print(f"Step {i}: Weight {name} has NaN!")
                has_nan_weight = True
                break
                
        print(f"Step {i} completed. Loss: {loss.item()}")
        if has_nan_grad or has_nan_weight:
            break

def test_abs_grad():
    x = torch.zeros(2, dtype=torch.complex64, requires_grad=True)
    y = torch.abs(x)
    loss = torch.nn.functional.l1_loss(y, torch.ones_like(y))
    loss.backward()
    print("Gradient of abs(0) with L1 loss:", x.grad)

if __name__ == '__main__':
    test_abs_grad()
    debug()
