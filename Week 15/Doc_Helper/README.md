# Document Helper — Week 15

For every weekly README, one LangChain chain writes a summary and a second one extracts facts (week, project, libraries) as a Pydantic object. A rule-based check tests whether the facts are in the text.

## Run

Start the Ollama app, then:

```powershell
python -m pip install -r requirements.txt
python src/main.py
python src/main.py "path/to/file.md"
```

## Results (READMEs of Weeks 02–06)

| Check | Result |
|---|---:|
| Week number correct | 5/5 |
| Libraries that appear in the text | 28/28 |
| Project name appears in the text | 5/5 |
| Summary under 40 words | 5/5 |

The check has limits. For Weeks 02 and 05 the "project" is really the page title, and for Week 06 the model left out Python. Both pass, because the check only asks whether what was extracted appears in the text.
