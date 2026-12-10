"""Publish only observed metrics; missing final analyses are a hard error."""

import json, hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads((ROOT / p).read_text())


def main():
    val = read("reports/validation_complete_official.json")
    assert val["passed"]
    train = {
        a: read(f"outputs/lora_{a}_60steps/training.json") for a in ["clean", "aged"]
    }
    pcm = {a: read(f"outputs/demo_{a}_official/pcm_validation.json") for a in train}
    gen = {a: read(f"outputs/demo_{a}_official/generation.json") for a in train}
    analysis = {
        a: read(
            "reports/analysis_" + a + ("_official" if a != "original" else "") + ".json"
        )
        for a in ["original", "clean", "aged"]
    }
    probe = read("reports/era_probe.json")
    rights = read("reports/rights_audit.json")
    aug = read("reports/augmentation_selected.json")
    lines = [
        "# DeepMIR Module 2：文件方法預檢與資料查找結果",
        "",
        "**結論：已取得、量測資料，真實訓練兩個小規模 Repaint LoRA 並輸出可聽的 24 秒對照；尚未達到使用者要求的完整、可靠年代遷移成果。** 正式資料與品質驗證門檻未過，初次訓練還有文字格式偏差。不得把這批叫成做舊成功、旋律/歌詞完整保留、風格一致或 Lyra 原論文結果。",
        "",
        "## 交付怎麼聽",
        "",
        "1. 原版：既有實際 ACE 0.85 的 A + Code Monkey B。",
        "2. clean LoRA：沒有年代增強的訓練對照，A 重新生成。",
        "3. era LoRA：訓練時保留區域有年代增強，A 重新生成。",
        "",
        "主對照檔名均以 `-official-text.wav` 結尾；修正前檔案只保留作失敗紀錄。這是模型訓練後重新生成 A 的比較，不是對同一份 A 套強化濾鏡。所有 B 都與原版逐 sample 相同。",
        "",
        "## 已取得、已處理、已訓練",
        "",
        "|階段|實際完成|限制|",
        "|---|---|---|",
        "|取得|38 首完整 FMA MP3，CRC 與 SHA-256 已檢查|不是未壓縮原母帶；Music4All 未取得|",
        "|年代量測|每首 3 個 12 s 窗口；LTAS、rolloff、聲場、LUFS、crest、短時動態、quiet-frame proxy；38 份 MERT cache|底噪 proxy 混有音樂，不能當成 tape noise|",
        "|訓練選曲|10 首自動歌詞相符的 12 s 片段；2 個主要 artist IDs|ASR 可能漏詞；未人工對齊歌詞、beats、sections|",
        "|年代目標|19 首、5 位 artist 的 pre-2000 校準候選；另有 artist-disjoint heldout|不等於代表性年代統計；編碼/重製/風格混淆仍在|",
        "|模型|clean / aged 真實 decoder LoRA，各 60 步，rank16|是預檢，未達 1000–1500 首正式規模；訓練文字格式待重建|",
        "",
        "## 與文件的方法關係",
        "",
        "文件 §9.3–9.5 的訓練結構已落地：source = silence / protected B / silence；mask=1/0/1；target = modern / 同一 protected B / modern；全 latent loss。aged 組 source B 與 target B 都使用相同的 aged B。這點與把整個 target 當原始現代音訊不同。20 組實際 cache 及訓練 decoder hook 均核對過。",
        "",
        "年代增強以同一真實參照片段的聯合特徵作目標：513-tap LTAS EQ ±12 dB、tanh crest 擬合、side/mid width、LUFS gain；只改訓練中間 4–8 s，保留其前後 PCM。未添加尚未校準的噪音，也未完成 uniform ablation 或隨機 2/4/8 小節。這仍只是文件方法的一部分，並非完整實現。",
        "",
        "文件 p20 將製作質感與作曲/編曲差異區分開；因此不能承諾做舊會修好使用者聽到的和聲、groove 或音樂風格不一致。Code Monkey 2006 也在本 pre-2000 校準年代以外。",
        "",
        "特徵擬合殘差也沒有隱藏：10 組中短時動態 range 的絕對殘差中位數約 3.37 dB；近單聲道參照的 side/mid 目標最差落差約 66.69 dB。這些界限會影響年代增強的有效性。",
        "",
        "## 真實訓練證據",
        "",
        "|組別|固定診斷 noise / t=0.5 loss，前 → 後|步數|訓練秒數|",
        "|---|---:|---:|---:|",
    ]
    for a in train:
        lines.append(
            f"|{a}|{train[a]['before']['mean']:.6f} → {train[a]['after']['mean']:.6f}|60|{train[a]['seconds']:.1f}|"
        )
    lines += [
        "",
        "loss 下降只證明小資料的擬合，不能推論年代感、自然度或旋律忠實度提升。兩組相同 seed3029、資料、噪音、lr1e-4、CFG dropout0.15、attention LoRA q/k/v/o；base 凍結。",
        "",
        "**實作偏差與修復：** 第一輪訓練/推論漏了官方 language/lyric/end 標記及 instruction 尾冒號。已用官方 PromptMixin 修正推論並另跑兩組，未改歌詞文字；既有 60 步權重不會因此自動修正。`repair_training_conditions.py` 已提供重建程式，但本輪沒有把修正後 cache 重訓冒報為完成。",
        "",
        "## 固定 B 與接點核對",
        "",
        "|組別|A peak 原值|A 單獨防 clipping gain|A clipping樣本|B hash/逐樣本|接點 B−A RMS 100/500ms|生成秒數|",
        "|---|---:|---:|---:|---|---:|---:|",
    ]
    for a in pcm:
        p = pcm[a]
        lines.append(
            f"|{a}|{p['A_peak_before_gain']:.4f}|{p['A_only_anti_clip_gain']:.6f}|{p['A_clipped_samples']}|一致|{p['seam_B_minus_A_rms_db']['100']:.2f} / {p['seam_B_minus_A_rms_db']['500']:.2f} dB|{gen[a]['seconds']:.1f}|"
        )
    lines += [
        "",
        "B PCM SHA-256：`41f48e2e0c6c5bdbf38bc6c1a879e69362c9843688785983fdcfaddd511f25b4`。交付都是 24.0 s、44.1 kHz、stereo PCM16、1,058,400 frames，12.0 s 接點固定。B 原基準已有 3 個最大值樣本，保持不變。無全曲 normalization、無 crossfade、無 B output resampling。",
        "",
        "模型 raw 是 48 kHz float WAV，僅 A 重採樣及必要防 clipping；raw 另外保留。B latent 有逐步 source 注入，輸出再複製原 B PCM，不能把這當作模型學得的精確保留。raw 解碼 B RMS 誤差："
        + ", ".join(f"{a}={pcm[a]['raw_decoder_B']['rms_error']:.6f}" for a in pcm)
        + "。",
        "",
        "原版 A 句尾接近靜音，因此原版接點的 100/500 ms RMS 跳變約 47.62/47.70 dB，不能單憑新版本的較小數字判定銜接改善。",
        "",
        "0 秒後製延遲補償不表示模型延遲是 0；演唱 latency / beat 對齊尚未驗證。接點 RMS 只是一項量測，不是自然銜接的聽感結論。",
        "",
        "## 歌詞、旋律與年代驗證",
        "",
        "|A版本|ASR edit/23 reference words|ASR WER proxy|同時間 F0 中位絕對誤差|±100 cents 比例|",
        "|---|---:|---:|---:|---:|",
    ]
    for a, r in analysis.items():
        l = r["lyrics_diagnostic"]
        f = r["pitch_same_timestamp_proxy"]
        e = f["median_absolute_cents"]
        v = f["fraction_within_100_cents"]
        lines.append(
            f"|{a}|{l['edit_distance']}/23|{l['WER_proxy']:.3f}|{e if e is None else round(e,1)} cents|{v if v is None else round(v,3)}|"
        )
    lines += [
        "",
        "三版都先用同設定 Demucs 取 vocals，再本機 Whisper-base.en、簡單 autocorrelation；沒有以有無伴奏直接判斷自然度，也沒有移調、平移或 DTW 隱藏誤差。這些數值有分離洩漏、octave error、ASR 幻覺/漏詞限制，不能當人工 ground truth。未進行主觀盲聽；不能宣稱原詞或固定旋律已完整保留。",
        "",
        f"MERT 固定 ridge-linear 年代分類器：29 train tracks / 7 artists，6 heldout tracks / 2 artists；無 artist overlap；只對 {round(probe['heldout_accuracy']*6)}/6，balanced accuracy={probe['heldout_balanced_accuracy']:.3f}。固定首次 37 首 snapshot 重現相同結果，未調 heldout 挑好看分數。因此正式 era validation 未通過。",
        "",
        "## 資料來源與確切阻擋",
        "",
        "- FMA：https://github.com/mdeff/fma ；逐曲來源、年份證據、license 與下載 SHA 見 `reports/source_manifest.csv/json`。",
        "- Music4All：https://sites.google.com/view/contact4music4all 明示需寄信申請；本次沒有聯絡他人、沒有取得資料或假稱持有 metadata。",
        "- 正式年份不全：例如 Picture It All 的 2013 是原始發行年份，精確錄音年未證實；Bobb Trimble 再版/母帶不清已排除校準。",
        "- 9/38 首 MP3 內嵌 ND 訊號與 FMA 欄位衝突（也是預檢訓練的 9/10 首；初篩依 FMA 欄位，後續才發現來源矛盾），Monk Turner 另一作者頁也有 ND。這不是已核清權利的正式訓練 corpus，不能直接擴大或公開分發。",
        "- LOC 1900–1922 / Jamendo 保留作備援，未用來假冒本次目標年代資料。",
        "- 尚缺有效年代分類、底噪分離/校準、人工歌詞/節拍/段落、足夠 artist diversity、正式資料規模，以及修正文字格式後的重新訓練與盲聽。",
        "",
        "B 歸屬：Jonathan Coulton〈Code Monkey〉2006，沿用既有非商業課程試聽片段，未改寫原作、未公開分發。官方來源：https://www.jonathancoulton.com/2006/04/14/thing-a-week-29-code-monkey/ ，授權說明：https://www.jonathancoulton.com/faq/ 。",
        "",
        "## 檔案與重跑",
        "",
        "詳見 README.md 的 exact commands、asset_index.json 的版本與 `run_module2.py` 入口。所有 raw / adapters 在本輪獨立目錄下保存，沒有修改 Windows 原專案、Lyra 復現或團隊檔。沒有付費運算、第三方音訊處理上傳或歌手身份模仿。",
        "",
        str(ROOT),
        "",
    ]
    (ROOT / "REPORT.md").write_text("\n".join(lines))
    summary = {
        "formal_goal_complete": False,
        "acquired_full_songs": 38,
        "measured_songs": 38,
        "training_songs": 10,
        "arms": {
            a: {
                "training": train[a],
                "generation": gen[a],
                "pcm": pcm[a],
                "diagnostics": analysis[a],
            }
            for a in train
        },
        "era_probe": probe,
        "rights_conflict_count": rights["metadata_vs_embedded_conflict_count"],
        "validation": val,
    }
    (ROOT / "reports/final_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)
    )
    print("report saved with observed metrics")


if __name__ == "__main__":
    main()
