# DeepMIR 文件方法：Module 2 小規模實跑

這是 Cross_Era_Research_Plan.pdf §9.3–9.5 的實作預檢，不是已完成的正式年代遷移模型。與前次輸出 DSP 不同：對訓練資料的保留區間做年代增強，實際訓練 clean / augmented 兩個 ACE-Step Repaint LoRA，再用同條件重生成 DeepMIR 的前 12 秒。**後 12 秒 B 仍為原始基準 PCM。**

正式驗證尚未通過：MERT 分類器在 artist-disjoint 的 6 首 heldout 只判對 1 首；資料規模、權利訊號、錄音年份、人工歌詞/小節對齊與噪音校準仍有缺口。不要把本實驗當成完整論文結果、音樂風格已一致，或 Lyra 原論文分數。

## 已做與未做

- 已取得 38 首 FMA full 完整 MP3；逐檔 ZIP CRC、SHA-256；每首 3 個 12 秒片段計算製作特徵與 MERT 表徵。來源非未壓縮母帶。
- 10 首獨立歌曲通過「作者公開歌詞與獨立 ASR 在所選區間逐字相符」的自動篩選；仍非人工時間標記，不能排除 ASR 漏詞。來自 2 個主要 artist IDs，代表性有限。
- 以 19 首、5 個 artist IDs 的 pre-2000 校準候選，抽同一片段的聯合特徵目標；兩首母帶/再版不明的 Bobb Trimble 只保留量測、不納入校準。
- 訓練 source：silence / protected B / silence；mask=1/0/1；target：modern A / 同一 protected B / modern A。aged 組的 source B 和 target B 都是同一份 aged B，不要求模型把 B 還原現代。
- 真實官方 ACE-Step 1.5 base + decoder attention LoRA，rank 16，alpha 32，11,010,048 可訓練參數；clean/aged 各 60 步，同資料、seed、噪音、學習率及 loss 區域。
- 訓練實際張量已 hook 檢查；VAE cache、LoRA 權重、完整 raw decode 留在本機。
- 尚未完成正式 1000–1500 首 D1、可靠年份/權利正式門檻、人工歌詞/beat/section、隨機 2/4/8 小節、真實底噪校準、可靠年代分類器、uniform-vs-empirical 完整 ablation 與主觀盲聽。

## 年代增強細節

以 artist 均衡抽樣，再抽該 artist 一個實際片段的聯合特徵，不把每個特徵獨立亂抽。29 個三分之一倍頻程 LTAS 差值限制 ±12 dB，513-tap FIR 置中反射 padding 保留時長；tanh drive 0.01–10 對 crest factor 擬合；side/mid 幅度比例 0.05–4；依目標 LUFS 調整 ±18 dB；僅該訓練保留區間必要時降 gain 避免 clipping。目標與實際殘差逐曲記錄在 reports/augmentation_selected.json。

這不是所有年代特徵都已匹配：tanh 無法任意增加動態，頻譜/rolloff/響度互相影響。quiet-frame 能量含音樂，不能當成獨立底噪，因此沒有捏造 tape noise；noise augmentation 留待合法、可追溯噪音片段驗證。資料的 MP3 編碼、轉錄和重製仍可能是混淆因素。

## 試聽控制

原版基準：../outputs/01-DeepMIR-ACE085-clean.wav（既有實際 ACE 0.85 版本，24 s）。

新檔：outputs/DeepMIR-01-clean-LoRA-24s.wav、outputs/DeepMIR-02-era-LoRA-24s.wav。兩者 A 重新生成；不能稱為同一 A 的純 DSP 前後比較。兩者 B 都從原版 int16 PCM 直接複製；不做全曲 normalization、crossfade 或 B resample。

A 條件：原始 12 s melody guide、160 BPM / E major、原四行英文詞、seed 3029、cover strength 0.85、Euler 50 steps、CFG 7。為延續 melody-first，使用官方 cover/repaint 加「A guide LM hints、B 原音 encoded latent」的明示混合條件；這是本專案 extension，不是文件純 repaint 路徑或硬鎖 MIDI。沒有指定/模仿歌手身份。

raw decoder 是 48 kHz float WAV；只把 A 轉 44.1 kHz、必要時單獨降 gain。交付 24 s、44.1 kHz、stereo PCM16。B 原基準已有 3 個最大值樣本，原樣保留。最終 B bit-exact 來自輸出複製；raw VAE B 誤差另報，不能用輸出複製宣稱模型學會保留 B。

B：Jonathan Coulton〈Code Monkey〉2006 既有官方來源片段，沿用非商業課程試聽範圍；不是重新下載其他版本。歸屬與說明：https://www.jonathancoulton.com/2006/04/14/thing-a-week-29-code-monkey/ 、https://www.jonathancoulton.com/faq/ 。2006 不屬於本次 pre-2000 校準年代。文件的製作質感增強不會自動解決編曲、和聲、groove 不一致。

## 本機重跑入口（已使用的環境）

```bash
cd /workspace/scratch/e08f24560888/deepmir-module2-aging-20261204/document_module2_20261208
PY=/workspace/scratch/e08f24560888/hw3-module2-20261204/.venv/bin/python
$PY run_module2.py status
$PY run_module2.py verify-prep
# 僅在新的輸出目錄重訓/重生成；已完成的 render 拒絕覆寫
$PY run_module2.py prepare
$PY run_module2.py train --arm clean
$PY run_module2.py train --arm aged
$PY run_module2.py render --arm clean
$PY run_module2.py render --arm aged
$PY run_module2.py verify
$PY scripts/analyze_demo.py --arm original
$PY scripts/analyze_demo.py --arm clean
$PY scripts/analyze_demo.py --arm aged
```

每步可獨立執行，錯誤即停止。第一次 clean 推論因官方 cover 切換分支缺 non-cover text 而失敗，已補同一份 text/mask；失敗與重跑 log 分開保留，未冒稱第一次成功。

## 搬移與資料重建

本實驗只讀既有 HW3 的官方模型/程式位置；**沒有使用 HW3 的 3 首工程測試歌訓練本次 LoRA**。路徑可設定 `DEEPMIR_REFERENCE_ROOT`、`DEEPMIR_MODEL_ROOT`（含 checkpoints/）、`DEEPMIR_ACE_REPO`、`DEEPMIR_SILENCE`、`DEEPMIR_FMA_METADATA`。實作/權重與套件版本見 asset_index.json、requirements-observed.txt。腳本本身不安裝或更改原環境。

資料取得順序（重新使用前先處理 reports/rights_audit.json 中的衝突）：

```bash
$PY scripts/find_data.py --download
$PY scripts/extra_data.py --download
$PY scripts/curate_manifest.py
$PY scripts/features.py
$PY scripts/rights_audit.py
$PY scripts/download_models.py
$PY scripts/download_asr_base.py
$PY scripts/mert_features.py
$PY scripts/fetch_reference_text.py
$PY scripts/transcribe_context.py
$PY scripts/select_lyric_clips.py
$PY run_module2.py prepare
```

`era_probe.py` 固定讀取首次評估的 37 首 manifest snapshot；第 38 首是後來替補訓練歌，不回頭調 heldout 分數。資料下載是有大小/ETag/CRC/範圍驗證的公開 ZIP member 讀取，未抓整個 879 GiB archive。源資料、完整第三方歌詞與模型不放進交付程式 ZIP；新機需依 manifest 與 receipts 重新取得，這不是免下載的 standalone 套件。

FMA 官方：https://github.com/mdeff/fma 。Music4All 官方需寄信申請資料：https://sites.google.com/view/contact4music4all ，本次未聯絡作者、未取得 Music4All。LOC 1900–1922 / Jamendo 僅列備援來源，未混入本次年代統計。

目前 9/38 首的 MP3 授權標記與 FMA 欄位不一致，而且這 9 首都在 10 首預檢訓練中；逐曲 metadata 初篩後才發現這些不同來源的矛盾，不能回溯宣稱權利已核清。Monk Turner 的另一藝術家頁面也有 ND 訊號；資料不是已核清權利的正式 corpus。沒有分享 FMA 音檔、完整歌詞或 LoRA weights；權重僅留本機供回溯。不要將這批直接擴大成正式訓練資料或公開分發。

## 驗證的界線

`run_module2.py verify` 檢查下載雜湊、artist split、準備張量、兩組 loss、實際 inference 載入 LoRA、B latent 注入及交付 B PCM。`analyze_demo.py` 對三版 A 用同一 Demucs / Whisper / 簡單 autocorrelation 診斷，保留原時間軸，不自動移調或用 DTW 隱藏誤差。ASR/F0 是失敗篩檢，不是歌詞正確率、精確 melody score 或主觀自然度結論。固定 12 s 邊界也不代表拍點/演唱延遲已驗證。

## 本輪診斷後發現的格式問題（重要更正）

最初 60 步訓練/推論使用裸歌詞，漏了官方 `# Languages / # Lyric / <|endoftext|>` 包裝；instruction 也少冒號。這是本實作偏差，不能稱成官方格式完全正確。原權重、cache、失敗推論均保留。`prepare_official_text.py` 直接使用官方 PromptMixin 修正推論，兩組以 `--official-text` 另外重跑，同時保留原四行歌詞與旋律 guide。

```bash
$PY scripts/prepare_official_text.py
$PY run_module2.py render --arm clean --official-text
$PY run_module2.py render --arm aged --official-text
$PY run_module2.py verify --official-text
$PY scripts/analyze_demo.py --arm clean --official-text
$PY scripts/analyze_demo.py --arm aged --official-text
```

主對照檔名有 `-official-text.wav`。推論格式修正不會回頭改變已訓練權重；本輪不能因此宣稱正式訓練合格。`repair_training_conditions.py` 可建立另一份使用官方包裝、保留同一 source/target/mask 的訓練 cache，之後在正式資料門檻過關後，以 `run_module2.py train --arm … --official-text` 重訓；本輪不把它假報成已完成的新權重。

修正訓練格式的新權重另命名 `lora_<arm>_60steps_official`；若日後完成重訓，推論須加 `--official-text --adapter-official`，不要誤載舊權重。本輪主對照只修正推論格式。

資料篩選還含一首 2013 發行但未證實精確錄音年的候選；正式資料不能直接沿用這個 year label。首次自動對齊失敗稿與 3 首工程 fixture 的 CPU 探針不納入交付重跑主流程或正式分數。
