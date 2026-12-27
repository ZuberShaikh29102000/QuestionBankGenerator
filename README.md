# Question Bank Generator

Paste notes or upload a `.pdf`, `.docx` or `.txt` file and get a question bank, with answers,
explanations and the source line behind each one. Download it as CSV, JSON, DOCX or PDF.

## Run it

Needs Python 3.10 or later. Run the commands from this folder.

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py
```

macOS or Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

The app opens at http://localhost:8501. To try it without a key, choose **Offline** in the sidebar and
upload `samples/photosynthesis.txt`.

## Add the Groq key (for online mode)

Offline mode needs no key. For online mode, set `GROQ_API_KEY` as an environment variable or put it in a
`.env` file.

1. Copy the template and open the copy:

   Windows (PowerShell):

   ```powershell
   Copy-Item .env.example .env
   notepad .env
   ```

   macOS:

   ```bash
   cp .env.example .env
   open -e .env
   ```

   Linux:

   ```bash
   cp .env.example .env
   nano .env
   ```

2. Put your key after the `=` on one line, `GROQ_API_KEY=`, and save.
3. Start the app, or stop it and start it again if it is already running.

An environment variable that is already set takes priority over `.env`. Git ignores `.env`, so the key is
not committed.

## Choose a mode

| Mode | Needs | Notes |
|---|---|---|
| Online (default) | `GROQ_API_KEY` set on the machine running the app. Get a free key from [console.groq.com/keys](https://console.groq.com/keys) | Uses `openai/gpt-oss-120b`, an open model hosted by Groq. Your text is sent to Groq |
| Offline | Nothing | Rule-based, free and private, with simpler questions |

The page never asks for the key or shows it. Every online question also goes through the second AI check.

Groq's free plan limits tokens per minute and requests per day
([current limits](https://console.groq.com/docs/rate-limits)). The app sends small requests one at a time
and waits when Groq asks it to, so a large bank can take several minutes.

In online mode the sidebar shows how many Groq requests are left. The figure comes from Groq's latest reply
and covers everyone using the same key. To show it straight away, the app sends one tiny request each time it
starts, which uses one of the daily requests. Groq also limits tokens, which
are not shown.

`qbank/providers.py` also contains tested Claude and OpenAI clients, but the page does not use them.

## What it does

- **Controls:** 1 to 50 questions; MCQ, short and long answer; easy, medium, hard or a percentage mix.
- **Each question:** answer (MCQs have four options, one marked correct), explanation, source line,
  difficulty and Bloom's Taxonomy level.
- **Bloom mix:** set a target such as 30% / 50% / 20% across the six levels.
- **Duplicates:** near-duplicates are removed and replaced.
- **Support check:** each question shows its result, and whether the word check or the AI check gave it.
- **Single questions:** regenerate, edit or delete any one.

Empty, damaged, password-protected, scanned, unsupported and very short inputs each get a clear message.

## How it works

1. `extract.py` reads the file and cleans it: rejoins wrapped lines, drops repeated headers and page numbers.
2. `bank.py` fixes the type, difficulty and Bloom level of every question up front, so the mix is exact
   and not left to the model (offline mode can miss it, see Limits). It splits the text into sections and gives each batch of questions its own
   section, so questions cover the whole text.
3. `llm.py` or `offline.py` writes the questions.
4. `checks.py` rejects bad ones, and `bank.py` asks for replacements, up to two more rounds. If it still
   falls short, the app says so and does not pad the bank.
5. `export.py` writes the files. The DOCX and PDF have the questions first and the answer key on a new page.

**The support check has two layers.** The first is plain code: the quoted source line must really be in
the text, and the answer's numbers and key words must be there too. For MCQs and short answers, the answer
and the source line must also agree on negation: if only one of them has *not*, *never*, *no*, *cannot* or
*n't*, the question needs review. The second, in online mode, is a separate AI call that sees
only the source and the questions, and rejects answers the source does not support.

Questions that pass are marked "Supported by the text"; doubtful ones are marked "Needs review". The app and
all four exports also say which check gave that result:

- **word check only:** offline questions, edited questions, and any question the AI checker skipped.
- **AI check:** the AI checker also read the question and accepted it. It has the final say, so it can accept
  a question the word check doubted.

## Sample input and output

The input is [samples/photosynthesis.txt](samples/photosynthesis.txt). The output below is real and came from
**offline mode**, not from an AI model: 10 questions, all three types, mixed difficulty (30% easy, 50% medium,
20% hard). The full bank is in [output.json](samples/output.json), [output.csv](samples/output.csv),
[output.docx](samples/output.docx) and [output.pdf](samples/output.pdf). Offline mode picks questions at random, so your run will differ.

**MCQ** (question 2, medium, Remember)

> Which term best completes this statement? Very high temperatures reduce the rate of _____ because the
> enzymes involved lose their shape.
>
> A. photosynthesis ✓<br>
> B. chlorophyll<br>
> C. cellular respiration<br>
> D. dry conditions
>
> **Explanation:** The text uses "photosynthesis" in this statement.<br>
> **Source:** Very high temperatures reduce the rate of photosynthesis because the enzymes involved lose their
> shape.<br>
> **Source check:** supported (word check only)

**Short answer** (question 5, medium, Understand)

> Give the reason for this: "Very high temperatures reduce the rate of photosynthesis."
>
> **Answer:** Because the enzymes involved lose their shape.<br>
> **Explanation:** The text gives this reason directly.<br>
> **Source:** Very high temperatures reduce the rate of photosynthesis because the enzymes involved lose their
> shape.<br>
> **Source check:** supported (word check only)

**Long answer** (question 9, hard, Analyse)

> Compare photosynthesis and cellular respiration, and explain how they are related.
>
> **Answer:** Photosynthesis stores energy in glucose, while respiration releases that energy. Oxygen produced
> by photosynthesis is used in aerobic respiration, and carbon dioxide released by respiration can be used in
> photosynthesis. Cellular respiration is the process by which cells release energy from glucose. Glycolysis is
> the first stage of cellular respiration and takes place in the cytoplasm.<br>
> **Explanation:** A full answer uses these points and says how they connect.<br>
> **Source:** Photosynthesis stores energy in glucose, while respiration releases that energy.<br>
> **Source check:** supported (word check only)

## Screenshots

- [Input and settings](docs/screenshots/input.png)
- [Generated questions](docs/screenshots/questions.png)
- [Export buttons](docs/screenshots/export.png)

## Limits

- The support check reduces errors but does not remove them. Read the questions before using them.
- Offline mode matches patterns and does not understand the text. It is tuned for English prose and reaches
  only the Remember, Understand and Analyse levels. Its "What is ...?" and "State one key fact" questions are
  always labelled easy. The app tells you when a Bloom or difficulty target was missed.
- The negation check only looks for the words listed above, not for *without* or *fails to*, or for a wrong
  word such as *increases* in place of *decreases*. It can also flag a correct question, such as a
  fill-in-the-blank MCQ whose source line contains *not*.
- Duplicate detection compares words, so a full paraphrase can slip through.
- Edited questions are rechecked with the word check only, even if they had passed the AI check.
- Scanned PDFs need OCR first.
- The PDF download cannot show some scripts, such as Hindi or Chinese. Use the DOCX for those.
- On very long documents with few questions, only some sections are used. The app says when this happens.

## Hosting it

[.streamlit/config.toml](.streamlit/config.toml) sets `address = "localhost"`, so only this computer can open
the app. That is deliberate: anyone who can open the page can use the Groq key set on the machine.

Before hosting it:

1. Remove the `address` line, or set it to `"0.0.0.0"`, so other computers can connect.
2. Put the app behind a login. Everyone who opens it uses your Groq key and its limits.
3. Set `GROQ_API_KEY` in the host's secret settings, not in a `.env` file in the repository.
4. Serve it over HTTPS, because notes are sent from the browser to the server.

## Tests

Windows (PowerShell):

```powershell
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest
```

macOS or Linux:

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest
```

The tests use no API key, ignore the keys in any `.env` file and need no network. The Groq, Claude and OpenAI clients run against a local stub server.
