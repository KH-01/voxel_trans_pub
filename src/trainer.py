import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from src.model import APT
from src.dataset import APTDataset
from src.config import (
    D_MODEL, NHEAD, NUM_LAYERS, 
    BATCH_SIZE, LEARNING_RATE, EPOCHS, 
    MASK_PROB, PAD_Z_TOKEN, MASK_Z_TOKEN, GRID_SIZE,
    N_MAX
)

def train_corrected(data_dir):
    # --- ハイパーパラメータ ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # batch_size, lr, epochs are imported from config
    
    # データセットとデータローダーの準備
    # data_dir 以下の cif ファイルを読み込む
    dataset = APTDataset(cif_dir=data_dir)
    if len(dataset) == 0:
        print("No samples found. Check data directory.")
        return

    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    
    # モデル初期化
    model = APT(d_model=D_MODEL, nhead=NHEAD, num_layers=NUM_LAYERS).to(device)
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    # PAD(120)は無視するが、Z=0(Empty)は学習対象に含める 
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_Z_TOKEN) 
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-2)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    print(f"Starting MLM training on {device}...")

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        
        for i, batch in enumerate(dataloader):
            # batch shape: [Batch, N_MAX, 4] (uint8)
            batch = batch.to(device).long()
            
            # 1. ターゲット（正解）の保存
            z_target = batch[:, :, 0].clone()
            nx_target = batch[:, :, 1].clone()
            ny_target = batch[:, :, 2].clone()
            nz_target = batch[:, :, 3].clone()

            # 2. マスキング処理
            # 有効なデータ（PAD以外）のマスクを作成
            padding_mask = (z_target == PAD_Z_TOKEN)
            valid_indices = ~padding_mask
            
            # ランダムにマスク位置を決定
            rand_mask = (torch.rand(z_target.shape, device=device) < MASK_PROB) & valid_indices
            
            # 入力データの作成（cloneして書き換え）
            z_in = z_target.clone()
            nx_in = nx_target.clone()
            ny_in = ny_target.clone()
            nz_in = nz_target.clone()

            # マスク位置をMASKトークンに置き換え
            z_in[rand_mask] = MASK_Z_TOKEN
            # Pos MASK is effectively "unknown", can be handled by special token or simply using same "out of bounds" index like PAD
            # In APT.md: nx_in[rand_mask] = 29 (GRID_SIZE)
            nx_in[rand_mask] = GRID_SIZE
            ny_in[rand_mask] = GRID_SIZE
            nz_in[rand_mask] = GRID_SIZE

            # 3. 順伝播
            optimizer.zero_grad()
            # Transformerのpadding_maskオプションを使用してPADを無視
            logits = model(z_in, nx_in, ny_in, nz_in, src_key_padding_mask=padding_mask)

            # 4. 損失計算（マスクされた位置のみを抽出）
            # rand_maskがTrueの場所のみのLossを計算することで、恒等写像学習を避ける
            
            # ZのLoss
            loss_z  = criterion(logits['z'][rand_mask],  z_target[rand_mask])
            
            # 座標のLoss (範囲外PADトークンなどは学習しないようにしたいが、rand_mask は valid_indices 上でのみTrueなので安全)
            loss_nx = criterion(logits['nx'][rand_mask], nx_target[rand_mask])
            loss_ny = criterion(logits['ny'][rand_mask], ny_target[rand_mask])
            loss_nz = criterion(logits['nz'][rand_mask], nz_target[rand_mask])
            
            loss = loss_z + loss_nx + loss_ny + loss_nz
            
            # 5. 逆伝播
            if not torch.isnan(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                total_loss += loss.item()

            if i % 10 == 0:
                print(f"Epoch [{epoch+1}/{EPOCHS}] Step {i} Loss: {loss.item():.4f} (Z_loss: {loss_z.item():.4f})")

        scheduler.step()
        
        # Checkpoint (simplified)
        if (epoch + 1) % 5 == 0:
            torch.save(model.state_dict(), f"apt_checkpoint_epoch_{epoch+1}.pth")
            print(f"Saved checkpoint for epoch {epoch+1}")
