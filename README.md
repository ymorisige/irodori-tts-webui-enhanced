# Irodori-TTS Enhanced WebUI 

[Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS) のWebUIを拡張する、単一ファイル構成のカスタムWebUIです。  
本家リポジトリの環境にこのファイルを1つ追加するだけで、長文のバッチ処理やAIによる絵文字挿入が利用可能になります。

## ✨ 主な拡張機能

- **複数行の連続一括生成 (Batch Processing)**  
  テキストエリアに改行区切りで入力した文章を、1行ずつ独立したリクエストとして連続生成。長文朗読やセリフ集の一括作成に最適。

- **Gemini 2.5 Flashによる絵文字自動付与**  
  文脈を解析し、Irodori-TTS公式の音声制御記号（感情・息継ぎの絵文字）を自動挿入。  
  [Google AI studio](https://aistudio.google.com/api-keys)で無料枠のAPIキーを作成してください。(請求階層が無料枠であることを確認ください)

- **絵文字挿入プロンプト**  
  ニュースは淡々と、セリフは感情豊かに。

- **WAVファイルの自動結合 (Auto Merge)**  
  連続生成した音声を1つの繋がったWAVファイルとして自動マージ・プレビュー・保存。

## 🚀 導入手順

1. **ファイルの配置**  
   `gradio_app_enhance.py` を Irodori-TTS フォルダ（`gradio_app.py` がある場所）にコピー。

2. **依存ライブラリの追加（マージ機能用）**  
   ターミナルで以下のコマンドを実行します。
```bash
uv pip install soundfile
```

3. **WebUIの起動**  
   ターミナルで以下のコマンドを実行します。
```bash
uv run python gradio_app_enhance.py
```

## 💡 使い方

- **LLM Settings**: Google AI StudioのGemini API Keyを入力  
- **Text Input**: 文章を改行区切りで入力  
- **Add Emojis**: AIが最適な制御絵文字を自動挿入  
- **Generate**: 1行ずつ生成後、Merged Audioとして結合表示

## !! 複数行入力時の注意
   1行づつ生成するため生成の単位で声色が変わることがあります。
   Reference Audioを使用して声質を統一するようにしてお使いください。

## ⚠️ 免責事項

本スクリプトは有志による非公式拡張です。  
2026年4月時点の Irodori-TTS v2 仕様に基づきます。本体アップデートにより動作しなくなる可能性があります。  
Gemini API利用にはGoogleアカウントとAPIキーが必要です。APIキーの利用については利用者による自己責任です。