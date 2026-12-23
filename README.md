# Monad On-Chain Cat AI 🐱🔥

> A fun little boredom experiment: running a real 9-layer Convolutional Neural Network **100% on-chain inside a single Monad transaction** — no oracles, no off-chain verifier, no ZK proofs, just raw EVM integer math.

## What Is This?

Upload any photo + send **0.01 MON** in **1 transaction** to the smart contract on **Monad Testnet**:

- **If the on-chain CNN thinks it's a Cat (Action A):** swaps your `0.01 MON` directly for **TestUSDC** on a custom native-MON Uniswap V2 pool (seeded with `50 MON` / `10,000 USDC`) and sends the USDC straight to your wallet.
- **If it's NOT a Cat (Action B):** permanently burns your `0.01 MON` to `0x000000000000000000000000000000000000dEaD`.

### Under the Hood
- **Model (`MCNN v3`):** 9-layer MobileNet-style depthwise-separable CNN (`32×32×3` RGB input → `3,072` bytes calldata), trained on **Oxford-IIIT Pet + CIFAR-10 + CIFAR-100** with cross-resolution Knowledge Distillation from `ConvNeXt-Tiny` and Post-Folding QAT.
- **On-Chain Storage:** `15,316 bytes` (`14.96 KB`) packed `int8` weights + big-endian `int32` biases stored via **SSTORE2** (well under Monad's 128 KB contract limit).
- **On-Chain Compute:** `414,336` multiply-accumulates executed in inline **Yul** (`~22.9M gas` total, fitting inside Monad's `30M` per-tx gas limit) — verified **bit-for-bit identical** to Python `int64` inference.

---

## Project Structure

```text
├── cat_model/      # PyTorch GPU trainer, quantization/export, and CLI image tester
├── contracts/      # Hardhat project: SSTORE2, MonadCatClassifier (Yul), TestUSDC, Native-MON Uniswap V2
└── frontend/       # Vite + React + Tailwind CSS + RainbowKit web app (Monad Testnet)
```

---

## Quick Setup

### Prerequisites
- **Python 3.10+** with PyTorch (CUDA optional, recommended if retraining) + Pillow + NumPy
- **Node.js 20+** and `npm`

---

### 1. AI Model (`cat_model/`)

Pre-trained quantized weights (`cat_model/monad_cat_cnn.bin`) are already ready to test, or you can retrain on your own GPU:

```powershell
cd cat_model

# Test any image against the exported quantized binary (pure int64, matches Solidity bit-for-bit)
py test_cat_image.py path\to\your_photo.jpg

# (Optional) Retrain MCNN v3 from scratch on GPU
py train_cat_cnn_model.py
```

---

### 2. Smart Contracts (`contracts/`)

```powershell
cd contracts
npm install

# Run local Hardhat tests (verifies bit-exact Python == Solidity scores, swap, burn, and < 30M gas)
npx hardhat test
```

To deploy to **Monad Testnet** (`chainId: 10143`):

1. Copy `.env.example` to `.env` and add a funded `PRIVATE_KEY` (`> 52 MON` testnet tokens for the `50 MON` pool seed + gas).
2. Run the deploy script (writes all addresses to `contracts/cat_config.json` and mirrors them to `frontend/src/cat_config.json`):

```powershell
npm run deploy:all:testnet
```

---

### 3. Frontend (`frontend/`)

```powershell
cd frontend
npm install
npm run dev
```

Open **http://localhost:5173**, connect your wallet (it will prompt you to switch to **Monad Testnet**), drag & drop any photo, and submit!

*(To deploy on Netlify, set Base directory = `frontend`, Build command = `npm run build`, Publish directory = `dist` — `frontend/netlify.toml` is already configured.)*

---

## Current Monad Testnet Deployment (`chainId: 10143`)

| Contract | Address |
|---|---|
| **MonadCatClassifier** | `0x21AA0112Da71e706cF49765a2bB3C37CB75b35a0` |
| **SSTORE2 Weights (`monad_cat_cnn.bin`)** | `0x7Ed8c1E8f22D7d20Eee54602878626aC03D6b6D9` |
| **Native MON / USDC Pair** | `0x9414461155E75F088cCA87760B4333dDec5de5f5` |
| **UniswapV2Factory** | `0x12E7D526576984d9f4d5BBf3c0FA9dBbC82062Cb` |
| **TestUSDC** | `0x1860e8C65C38Adc2D925F757A20B831A465f8547` |

---

## Disclaimer

This is strictly a **for-fun experimental project** built out of curiosity — the tiny `32×32` on-chain CNN is not adversarially secure and is meant for testnet tinkering, not real funds. Have fun!
