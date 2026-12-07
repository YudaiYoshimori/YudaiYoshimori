# Yudai Yoshimori

データ分析・機械学習のポートフォリオです。
ベイズ統計（階層ベイズ / MCMC）や機械学習、深層学習を使った推薦モデルを中心に、分析を意思決定や運用につなげる仕組みづくりに取り組んでいます。

> 各リポジトリのデータは、公開データセットまたは同梱の生成器で作った架空のデータです。実在の企業・顧客のデータは含みません。

## Featured Project

### [自販機のおすすめ飲料ランキング（DeepFM）](https://github.com/YudaiYoshimori/vending-recommendation-deepfm)
自販機ごとに「どの飲料を何コラム入れるか」と「時間帯ごとの表示順」を決める推薦システム。
モデル開発だけでなく、学習・検証・推論・監視・API 配信までを一つのパイプラインとして設計しています。

- **モデル**: 立地・時間帯・気温予報・直近の販売から、DeepFM で販売本数を予測。在庫があった時間を露出量にした Poisson 損失で、売り切れの影響を抑える
- **MLOps**: Databricks Jobs で定期学習し、MLflow で過去モデル（champion）と比較してから登録。Feature Store、データプロファイリング、ドリフト検知まで実装
- **配信**: バッチ推論の結果を S3 に書き出し、FastAPI（AWS ECS）から配信。GitHub Actions で lint / test / deploy のワークフローを用意（実環境へのデプロイは未確認）
- **評価**（架空データ・3シード平均）: NDCG@5 は人気順 0.918、FM 0.927 に対し DeepFM 0.953。生成器の真の需要で採点した配置の販売本数は理想比 0.988

`Python` `TensorFlow` `Databricks` `MLflow` `Feature Store` `FastAPI` `AWS` `GitHub Actions`

## Other Projects

### [Bayesian AB Testing Dashboard](https://github.com/YudaiYoshimori/bayesian-abtest-dashboard)
A/B テストの結果をベイズ推定で評価し、施策の採用・棄却の判断を助ける Streamlit アプリ。

- 階層ベイズモデル（NumPyro / NUTS）で A群・B群の指標を推定し、「B が A を上回る確率」を算出
- 指標の種類（件数・金額・率）に合わせて、負の二項分布・対数正規分布・ベルヌーイ分布を使い分け
- カテゴリ別の効果を部分プーリングで推定し、設定ファイルのしきい値で採用・棄却・中立を判定
- CSV / Excel のアップロード、ガードレール指標の監視、Docker での起動に対応

`Python` `NumPyro` `Streamlit` `Docker`

### [ユーザー単位の LTV 予測モデル](https://github.com/YudaiYoshimori/ltv-prediction-bayes)
購買履歴から、顧客ごとの翌月の購買確率と 1 年間の CLTV を推定するモデル。

- Abe モデルを階層ベイズ（NumPyro / NUTS）で実装し、購買が少ない顧客も母集団の情報で補って推定
- 購買間隔・離脱・購買金額をモデル化し、再生方程式を数値的に解いて割引後の CLTV を算出
- 応用例として、推定した顧客の状態に応じたクーポン施策の出し分けを試作・評価
- 気象を購買ペースに組み込んだ軽量版（経験ベイズ / Laplace 近似）も試作。顧客1万人・1年分を2コアで約90秒で推定し、Databricks 向けに設計

`Python` `NumPyro` `JAX` `Databricks`

## Skills

- **統計モデリング**: 階層ベイズ、MCMC、A/B テスト、傾向スコアマッチング、生存・離脱モデル
- **機械学習**: 推薦モデル（FM / DeepFM）、需要予測、LTV 予測
- **MLOps**: Databricks、MLflow、Feature Store、Docker、GitHub Actions、FastAPI
