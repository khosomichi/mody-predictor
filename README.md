# 🧬 MODY遺伝子型予測システム (One-vs-Rest)

患者の臨床情報からMODY（若年発症成人型糖尿病）の遺伝子型を予測する機械学習Webアプリケーションです。

## 🎯 対象MODYタイプ

- **GCK/MODY2** - グルコキナーゼ遺伝子変異
- **HNF1A/MODY3** - 肝細胞核因子1α遺伝子変異
- **HNF1B/MODY5** - 肝細胞核因子1β遺伝子変異
- **HNF4A/MODY1** - 肝細胞核因子4α遺伝子変異

## 🔬 技術仕様

- **アルゴリズム**: Random Forest (One-vs-Rest方式)
- **特徴**: 空欄項目があっても予測可能（欠損値は訓練データの平均値で自動補完）
- **フレームワーク**: Streamlit

## 📊 入力項目

- 基本情報（家族歴、性別、診断時年齢）
- 身体測定（身長、体重、BMI）
- 糖尿病関連（インスリン導入までの年数、初回HbA1c）
- 血糖・インスリン検査（空腹時血糖、空腹時インスリン、CPRインデックス、ΔCPR）
- HOMA指数（HOMA-β、HOMA-R、インスリンインデックス）
- 脂質検査（総コレステロール、中性脂肪、HDL、LDL）
- 腎機能検査（クレアチニン、尿素窒素、尿酸）

## 🚀 使い方

1. 利用可能な検査値を入力
2. 「予測実行」ボタンをクリック
3. 各MODYタイプの予測確率と信頼性を確認

## ⚠️ 注意事項

- 本システムは研究目的のツールです
- 臨床診断には必ず遺伝子検査と専門医の判断が必要です
- 入力項目が多いほど予測精度が向上します

## 📁 ファイル構成

```
mody-predictor/
├── mody_app_ovr.py          # Streamlitアプリ本体
├── requirements.txt          # 依存ライブラリ
├── mody_types_ovr.pkl       # MODYタイプリスト
├── mody_ovr_gck_model.pkl   # GCK分類モデル
├── mody_ovr_hnf1a_model.pkl # HNF1A分類モデル
├── mody_ovr_hnf1b_model.pkl # HNF1B分類モデル
├── mody_ovr_hnf4a_model.pkl # HNF4A分類モデル
├── imputer_ovr.pkl          # 欠損値補完器
├── scaler_ovr.pkl           # 標準化器
└── feature_names_ovr.pkl    # 特徴量名リスト
```

## 🛠️ ローカル実行

```bash
pip install -r requirements.txt
streamlit run mody_app_ovr.py
```

## 📜 ライセンス

研究・教育目的での使用を想定しています。
