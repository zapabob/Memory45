# Memory45

Memory45 は、画像と言葉を一緒に読む小型の Inkling ループモデルと、訂正・削除できる日英の人格記憶です。Inkling‑2‑Mini の反復構造を保ち、24層のうち6〜17番を3回ずつ通します。45 MB は、モデルを配備したフォルダーの上限 **45,000,000 バイト**です。実行時RAM、Python環境、外部の会話用GGUF、元の台帳は別に扱います。

![Memory45のネイティブVLTと記憶の読み書き](docs/architecture-ja.png)

## 自分の人格を作る

1. [SOUL.md](SOUL.md) の合成例をコピーし、名前・話し方・応答方針を編集します。[Memory.md](Memory.md) には、最初に覚えさせる事実と日英の質問・答えを記入します。個人用のコピーと生成した人格は `local/` 以下に置けます。
2. 初期化コマンドを実行します。モデルやネットワーク接続がなくても使えます。

   ```sh
   python runtime/memory45_defaults.py local/persona --defaults-dir .
   ```

3. `local/persona/identity.json` の UUID がこの人格の識別子です。同じディレクトリを使い続けます。初期化コマンドは既存の人格を上書きしません。初期ファイルは新しい人格の出発点です。訂正・削除後に古い初期ファイルを再インポートすると、古い値を再登録することになるので、更新には現行版を使ってください。

通常チャットで `--persona` を指定すると、UUIDを照合し、現行の記憶ヘッドにある名前・性格・話し方を読み出します。`identity.json` に残る初期文面は使いません。訂正を反映した次の質問から新しい値を使い、撤回した項目は会話用モデルに渡しません。日記に相当する記憶は質問に対応する値だけを渡します。`native-profile.json` はVLTの記憶ヘッド用、`lora-profile.json` は標準GGUF LoRAの再学習用です。

## VLTで読む・更新する

テストした環境は Python 3.12 / CPU です。リポジトリはソース配布です。モデルの重みは同梱していません。学習済みのMemory45 VLTを持っている場合は、その `backbone` ディレクトリから新しい配備先を作れます。初期サンプルの人格を引き継がず、新しく作った人格の記憶を学習します。

```sh
python -m pip install -e .
memory45 setup PATH_TO_VLT/backbone local/model
memory45 fit local/model local/persona/native-profile.json
memory45 ask local/model IDENTITY_UUID RETURNED_REVISION "あなたの名前は何ですか？"
memory45 visual local/model PATH_TO_IMAGE "What is the main color on the card?"
```

`IDENTITY_UUID` には人格設定の UUID、`RETURNED_REVISION` には直前の `fit` の出力を指定してください。モデルを切り替えるときは同じ人格と現在の記憶版を使います。通常チャットでは、自分で起動したローカルの llama-server のアドレスとモデル名を指定します。

```sh
memory45 ask local/model IDENTITY_UUID RETURNED_REVISION "あなたの名前は何ですか？" --target-mode chat --target-model MODEL_ALIAS --target-url http://127.0.0.1:8080 --persona local/persona/identity.json
```

記憶を訂正する場合は現行プロフィールの該当値を直し、`memory45 fit local/model CURRENT_PROFILE --previous-revision RETURNED_REVISION` を実行します。削除は該当するすべての紐付けを取り除くか、答えを null にして同様に反映します。保存先は現在のヘッドを原子的に切り替え、古い版に対する読み出しを拒否します。配布済みのコピー・履歴・台帳はそれぞれ別に管理します。

### Hakuaを記憶の正本にする

[Hakua連携のセットアップ](integrations/hakua/README.md) 後、新しい人格を作るときに `--with-hakua` を付けると初期台帳と `bindings.json` ができます。その後は台帳の現行版からVLTを更新します。記憶を整理する `--sleep` は明示したときだけ選択中のエピソードに適用します。

```sh
python runtime/memory45_defaults.py local/ledger-persona --defaults-dir . --with-hakua
memory45 setup PATH_TO_VLT/backbone local/ledger-model
python runtime/memory45_vlt_hakua.py local/ledger-model local/ledger-persona/hakua local/ledger-persona/bindings.json
```

### GGUFで使う

標準の llama.cpp `--mmproj` と `--lora` で、小型VLT本体と対応する人格LoRAを動かせます。[オフライン再学習手順](writer/README.md) の `--profile` に初期化で生成した `lora-profile.json` を指定してください。`--kit` は対応するGGUF配布物のディレクトリです。LoRAは対象GGUFの重みと語彙に結び付いています。異なるGGUF間では、共通の人格・現行台帳とVLTの読み出し口を使うのがこの実装の接続方法です。

#### 現在の質問で有効になるLoRA

通常会話と記憶の呼び出しを分ける activated LoRA も試せます。対応キットの埋め込みテンプレートは、現在の質問が登録済みのとき、または英語の `/recall `・日本語の `想起：` で始まるときにアダプターを有効にします。新しい質問を登録した人格には明示的な接頭辞を使えます。無関係な日英12問では、装着前後の回答・終了理由が12/12で一致しました。削除後の登録済みの残存回答は6/6、明示的に呼び出した新しい言い換えは1/6でした。未知の質問を明示的に呼び出すと4問中3問で記憶語が出ました。[再学習手順](activated/writer/README.md) · [呼び出し条件別の成績](evaluation/activated-lora.json) · [独立試験](evaluation/activated-holdout/comparison.json)

## 画像を読むモデルを再学習する

コンパクト言語チェックポイントを持っている場合、[視覚と言語ループの学習コード](runtime/train_memory45_native_vlt.py) でVLTを作れます。最初から試すには、下の上流リビジョンの `config.json`、`tokenizer.json`、`chat_template.jinja` を同じディレクトリに置き、乱数初期化した言語チェックポイントを作成します。報告値を測定した言語チェックポイントには、これに加えて日英93件の蒸留学習が入っています。[上流リビジョン](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9)

```sh
python runtime/memory45_loop.py PATH_TO_UPSTREAM_FILES local/text-seed
python runtime/train_memory45_native_vlt.py local/text-seed PATH_TO_UPSTREAM_FILES/config.json local/visual-trial
```

## 実測した範囲

| 条件 | 結果 |
|---|---|
| [Markdown初期値からの登録・訂正・撤回](evaluation/defaults.json) | 日英の名前は そら → なぎ → 未登録。別の記憶は全段階で保持。更新中の最大40,985,124バイト |
| 学習後に用意した赤・青の画像と日英の質問16組 | ネイティブVLTは16/16、GGUFの単一発話チャットは14/16 |
| Hakuaの登録・訂正・削除・睡眠後の記憶 | 既知の聞き方は各8/8。新しい言い換えは順に4/8、4/8、5/8、6/8 |
| 無関係な質問へのHakua記憶の開示 | 各段階で0/12。同じ質問を段階ごとに再使用 |
| 新しい12人格、登録別名からの読み出し | ネイティブ記憶ヘッド、ローカルMemTとも72/72。人格単位の対応あり正確McNemar検定は p = 1 |
| 同じ8問の外部GGUF通常チャット、単体 → VLT記憶あり | Qwen3.5‑2Bは3/8 → 7/8、元のInkling‑2‑Miniは0/8 → 1/8、Pythia‑70Mは0/8 → 0/8 |

外部モデルは最終回答の完全一致と正常終了で採点しました。元のMini単体は5件が出力長上限、1件が時間切れでした。画像試験は小さな合成札の色名です。自由な会話能力、一般知識の2B相当、MemTへの優位性や任意の個人記憶の漏えい防止は実証していません。記憶ヘッドには復元可能な答えのトークンが入ります。自分の人格を作った後のフォルダーを公開するときは、含まれる情報を確認してください。[実測値](evaluation/results.json) · [対応比較図](evaluation/paired-aliases.png) · [視覚試験の全回答](evaluation/visual-confirmation.json)

## テストとライセンス

初期化のテストは `python -m unittest discover -s tests -p test_defaults.py`、実行環境と上記のHakua連携を入れた後は `python -m unittest discover -s tests` で実行できます。

Inkling2 OS由来のランタイムとこのリポジトリの初期化コードは[MIT](LICENSE)です。Hakua連携パッチと同梱のオフラインLoRAライターは各ディレクトリのライセンスに従います。新たに学習した小型VLT・合成人格の重み、公開用の合成例は[Apache-2.0](licenses/Apache-2.0.txt)です。[出典と実験条件](docs/provenance.md)
