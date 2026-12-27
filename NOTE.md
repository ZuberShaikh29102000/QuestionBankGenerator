# Note on my approach

## 1. Approach

My default model is `openai/gpt-oss-120b` on Groq, because it is open and has a free plan. Users only choose Online (Groq) or Offline (rules, no AI). The key stays on the server.

Python decides each question's type, difficulty and, if set, Bloom level before the model is called. The model only fills those slots and must reply in a fixed JSON structure. One prompt writes the questions and a second checks the answers.

I split text at paragraph breaks, or at sentences if a paragraph is too long. Each batch gets its own section, to cover more of the text. Groq gets at most 4 questions and about 5,000 characters per request, to fit its free limit.

## 2. Stopping made-up questions

- The prompt says to use only the source and to copy a source line exactly.
- Code drops any AI question whose source line is not in the text.
- Code flags answers with numbers or key words missing from the source, and short answers or MCQs where only the answer or only the source line says "not".
- A second AI call rejects unsupported answers. The app asks for replacements twice, then warns instead of padding the bank.

This reduces errors but does not remove them all.

## 3. Testing quality

Automated tests cover the rules, such as valid MCQs, duplicates, invented source lines and negation. Judging whether a question is good needs a person to read it.

**Good (offline):** "Give the reason for this: 'Very high temperatures reduce the rate of photosynthesis.'" Answer: "Because the enzymes involved lose their shape." It is clear and tests a cause.

**Bad (offline):** "Compare photosynthesis and chlorophyll, and explain how they are related." One is a process and the other is a pigment used in it, so comparing them makes little sense. The rule only sees that both terms appear often. It passes the word check, so "supported" does not mean "good".

**Groq:**

- [TODO: number of questions I read, and how many were good]
- [TODO: one good Groq question, and why]
- [TODO: one bad Groq question, and why]

## 4. Where it fails

It can miss paraphrased duplicates and wrong answers that reuse the source's words. Scanned PDFs need OCR first.

- **Long documents:** a small bank uses only some sections, and the app says so. I would let users choose chapters.
- **Cost:** the AI check roughly doubles the calls. I would cache results and use a smaller model for easy questions.
- **Speed:** Groq requests run one at a time to respect the free limit. A paid plan would allow parallel requests.
- **Many users:** the app runs on localhost and keeps banks in memory. I would add login, a job queue, a database and per-user limits.
