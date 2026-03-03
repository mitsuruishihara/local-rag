# Local RAG Prototype

社内ドキュメント向けのローカルRAGプロトタイプです。  
`Ollama` を LLM / Embedding に使い、`Qdrant` をベクターストアとして使います。

Python 側は標準ライブラリのみで実装しているため、まずは Docker で 2 サービスを起動すれば動かせます。

## 構成

- `Ollama`: 回答生成と埋め込み生成
- `Qdrant`: ベクター検索
- `app/rag_cli.py`: 取り込み・検索・対話用 CLI
- `sample_docs/`: 動作確認用のサンプル文書

## 前提

- Docker Desktop が使えること
- メモリは最低 8GB、できれば 16GB 以上

## 起動

```bash
cd /Users/ishiharamitsuru/rag-local-prototype
docker compose up -d
docker compose exec ollama ollama pull llama3.2:3b
docker compose exec ollama ollama pull nomic-embed-text
```

`Makefile` を使うなら次でも同じです。

```bash
make up
make pull-models
```

`llama3.2:3b` は軽めの会話モデルです。精度優先なら別モデルに差し替えてください。

## インデックス作成

まずはサンプル文書を取り込みます。

```bash
python3 app/rag_cli.py ingest sample_docs
```

または:

```bash
make ingest-sample
```

社内文書を試す場合は `.md` または `.txt` を置いたディレクトリを指定してください。

```bash
python3 app/rag_cli.py ingest /path/to/internal-docs
```

## 質問

単発質問:

```bash
python3 app/rag_cli.py ask "入社初日にやることは？"
```

対話モード:

```bash
python3 app/rag_cli.py chat
```

または:

```bash
make chat
```

## リセット

```bash
python3 app/rag_cli.py reset
```

## 環境変数

必要ならモデル名や接続先を変更できます。

```bash
export OLLAMA_URL=http://localhost:11434
export QDRANT_URL=http://localhost:6333
export OLLAMA_CHAT_MODEL=llama3.2:3b
export OLLAMA_EMBED_MODEL=nomic-embed-text
export QDRANT_COLLECTION=company_docs
export RAG_CHUNK_SIZE=900
export RAG_CHUNK_OVERLAP=120
```

## 次にやるとよいこと

- PDF / DOCX ローダー追加
- メタデータ検索追加
- 回答ログ保存
- 簡単なWeb UI追加
