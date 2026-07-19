# Weld Response Space

24件のレーザー溶接実験を、`id=0` の1点学習から `id=0..23` の累積学習まで段階表示するローカルHTMLアプリです。

## 構成

- `train_models.py`: 24段階×2モードの残差MLPを学習し、中間ファイルを生成
- `artifacts/models.json`: 学習済み重み・GP信頼度計算情報・メタデータ
- `app/generated/models-data.js`: HTMLが直接参照する同内容のブラウザ用データ
- `app/index.html`: インタラクティブビューア

モデルは3入力（`p1`, `p2`, `t`）、2出力（`T`, `S`）の全結合ニューラルネットで、2個の残差ブロックを持ちます。

物理式ありモードは、`docs/model_abstraction.md` と `docs/process_theory.md` の抽象式を次の形で使用します。

```text
prediction = physics_anchor + confidence * neural_residual
loss = data_mse + 0.16 * low_confidence_anchor_penalty
```

信頼度は入力空間上のRBFカーネルによるガウス過程の事後分散減少量です。物理式ありモードでは、要件どおり表示・ゲート用の信頼度を2倍して1でクリップします。

## 実行

既存のPython環境で次を実行すると、CSVから学習結果を再生成できます。

```powershell
python train_models.py
```

生成後は `app/index.html` をブラウザで開いてください。Plotlyとモデルデータをローカル同梱するため、Webサーバーやインターネット接続は不要です。

## 注意

24件・固有条件10点の暫定モデルです。透明度はモデルの正しさの確率ではなく、「観測入力に支えられている程度」を表します。物理アンカーも厳密な物理法則ではなく、未観測領域の形状を安定させる抽象的な事前仮説です。
