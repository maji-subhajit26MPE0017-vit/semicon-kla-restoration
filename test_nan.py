import torch
import torch.nn.functional as F
from models.nafnet_layerwise import LayerWiseNAFNet
from utils.losses import CombinedLoss

def test():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = LayerWiseNAFNet(
        in_c=1, out_c=1, width=48,
        middle_blk_num=2,
        enc_blk_nums=[2, 2, 2, 2],
        dec_blk_nums=[2, 2, 2, 2]
    ).to(device)
    
    criterion = CombinedLoss(alpha=0.05, beta=0.1).to(device)
    scaler = torch.amp.GradScaler('cuda') if device == 'cuda' else None
    
    # Dummy data
    x = torch.rand(8, 1, 128, 128).to(device)
    y = torch.rand(8, 1, 128, 128).to(device)
    
    with torch.amp.autocast('cuda'):
        out = model(x)
        loss = criterion(out, y)
    
    print("Out has nan:", torch.isnan(out).any().item())
    print("Loss has nan:", torch.isnan(loss).any().item())
    print("Loss value:", loss.item())
    
    # Check individual losses
    with torch.amp.autocast('cuda'):
        char = criterion.char(out, y)
        edge = criterion.edge(out, y)
        freq = criterion.freq(out, y)
        
    print(f"Char: {char.item()}, Edge: {edge.item()}, Freq: {freq.item()}")
    
if __name__ == '__main__':
    test()
