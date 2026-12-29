# Deploy the FAR / DFARS demo

Visitors use a browser. The owner supplies one OpenAI API key. [Streamlit Community Cloud](https://streamlit.io/cloud) provides hosting. The owner pays for [OpenAI API usage](https://openai.com/api/pricing/). The app opens in **local mode** unless you select demo mode in Streamlit secrets.

## 1. Prepare access

1. Merge the reviewed Step 11 pull request into `main`. On [GitHub](https://github.com/wallyabed6-cpu/far-rag-assistant), confirm that `app.py`, `requirements.txt` and the prebuilt files under `index/` are present.
2. In the [OpenAI Platform](https://platform.openai.com/), select a dedicated project with API billing and access to [GPT-6 Luna](https://developers.openai.com/api/docs/models/gpt-6-luna). Review the project's usage and billing controls before sharing the app publicly.
3. Open [API keys](https://platform.openai.com/api-keys), click **Create new secret key**, name it for this demo, and copy it into a password manager. The app uses the Chat Completions endpoint. Keep the key out of GitHub, screenshots, chat and the public question box.

## 2. Create the app

1. Open [share.streamlit.io](https://share.streamlit.io/) and sign in. Connect the GitHub account that administers the repository. Complete the authorization prompt if shown.
2. Click **Create app** in the upper right. Choose **Yup, I have an app**.
3. Enter these values. If the repository does not appear in the dropdown, paste its name.

| Field | Value |
| --- | --- |
| Repository | `wallyabed6-cpu/far-rag-assistant` |
| Branch | `main` |
| Main file path | `app.py` |
| App URL | `far-rag-assistant` if available, or another available subdomain |

4. Click **Advanced settings** and select Python **3.12**.
5. In **Secrets**, paste both lines below. Replace just the placeholder between the quotation marks with your project key.

```toml
APP_MODE = "demo"
OPENAI_API_KEY = "REPLACE_WITH_YOUR_PROJECT_KEY"
```

6. Click **Save**, then **Deploy**. Watch the build logs while Streamlit installs the dependencies. Wait for the page to display **Demo study tool, not legal advice.**
7. Open **Share** and verify public access. Copy the assigned URL and open it in a signed-out browser window before sharing it. The suggested subdomain is only a request until Streamlit assigns it.

[Deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) · [Secrets management](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management) · [Sharing settings](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app)

## 3. Check the public page

- Keep **Hybrid** selected. Choose the out-of-scope example about France. Expect the abstention message, a review notice and five inspectable passages.
- Click **New chat**. Enter `FAR 1.602-2`. Check that any answer has a working section link and that its quoted words appear under **Retrieved passages**. The hosted model may abstain if its evidence fails validation.
- Use only public questions. The app sends the current question and retrieved passages to OpenAI when generation is needed. It requests `store=false` and does not send previous turns. Streamlit keeps the last eight demo exchanges in session state.

### Costs and limits

`DAILY_LIMIT` in [config.py](config.py) defaults to **100 submissions per UTC day**, shared across visitors on one server. Each accepted submission reserves a slot before retrieval, including abstentions and provider failures. New chats and page reloads share the counter. The SQLite database stores only a date and a count. A fresh server filesystem can reset the counter. Separate replicas would count independently. Monitor provider usage because the counter cannot guarantee a billing ceiling.

The demo accepts at most 700 characters per question and requests at most 600 completion tokens. To rotate a key, open the app's **Settings → Secrets**, replace the key, save, verify the new key works and revoke the old one.

## How retrieval works

The [portable index](index/demo/) ships as ten parts of one ZIP file to fit the GitHub connection’s upload limit. The app joins them automatically. The archive includes Chroma vectors, the BM25 pickle and the source chunks. It covers 6,758 chunks from 4,793 sections in 99 parts. Chroma's CPU MiniLM model embeds both the indexed passages and incoming vector queries. Long inputs are split until every piece fits, then their vectors are averaged. The app checks the bundle checksum and opens a writable temporary copy. Only use the trusted repository bundle.

On the first vector or hybrid query, Chroma downloads its MiniLM model into the server cache. A cold start can take longer. The app never embeds the full corpus at startup. BM25 reads the saved keyword index. The [pilot](findings.md) used Nomic and local Qwen, so its measurements apply to that pipeline. The hosted demo needs separate evaluation.

### Resource check

The bundle is 14.3 MiB compressed and 32.2 MiB unpacked. A clean Python 3.12 test using real retrieval, the Streamlit test client and simulated hosted replies peaked at approximately 422 MiB of resident memory. Chroma also caches the MiniLM download and extracted weights on disk. The [Community Cloud resource guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app#resource-limits) lists approximate limits of 690 MB to 2.7 GB of memory, up to two CPU cores and up to 50 GB of storage. These limits can change. The local check does not measure concurrent traffic or guarantee cloud startup time.

## Test locally

With Python 3.12, from the repository root, run

```sh
python -m pip install -r requirements.txt
python tests/check_demo.py
python -m streamlit run app.py
```

The demo test uses real retrieval and a simulated API response. It needs no paid key. The first MiniLM download needs internet access. Without secrets the app uses local Ollama and Nomic as described in [data_notes.md](data_notes.md). To use the prebuilt MiniLM index with local Ollama answers, set `USE_MINILM_LOCALLY = True` in config.py. To test hosted generation locally, put the two secret settings in the ignored `.streamlit/secrets.toml` file and restart Streamlit.

Only rebuild when the source text or embedding procedure changes. Use the default 400-word chunk setting with 50-word overlap. Move any previous `index/local/minilm` build aside before changing the inputs. Run the following on a development machine and commit all parts under `index/demo/` and the matching `index/demo.sha256` together.

```sh
python scripts/02_chunk.py
python scripts/06_demo_index.py
python tests/check_demo.py
```
