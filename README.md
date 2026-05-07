# Hippocratic AI Coding Assignment - Magical Bedtime Story Weaver

Welcome to the Magical Bedtime Story Weaver! This project takes a simple bedtime story request and uses a multi-agent LLM architecture to craft, evaluate, and refine a high-quality story appropriate for children aged 5 to 10.

## Quick Start

### Prerequisites

- Python 3.8+
- An OpenAI API key

### Installation

1. Clone the repository and create a virtual environment:

```bash
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Set your OpenAI API key:

```bash
export OPENAI_API_KEY="your-api-key-here"           # Mac/Linux
$env:OPENAI_API_KEY="your-api-key-here"              # Windows PowerShell
```

4. Run the application:

```bash
python main.py
```

When the story is finished, the app can save it to a `.txt` file. Press Enter at the save prompt to use the default path in `stories/`, which is ignored by Git.

## Recent Improvements

- Agent status and error events now use Python's `logging` module instead of only ad hoc `print` statements.
- Finished stories can be saved to disk from the interactive flow.
- `Ctrl+C` exits cleanly during editing or save prompts instead of showing a traceback.

## System Architecture

The system employs a multi-agent workflow with an iterative self-reflection loop to ensure high-quality outputs, followed by a human-in-the-loop phase.

![System Diagram](diagram.png)

### Agents

- **Planner Agent** — Takes the user's story request and generates a structured outline (title, protagonist, setting, inciting incident, climax, resolution, and moral).
- **Storyteller Agent** — Writes the full bedtime story from the outline. Also handles revisions when the Judge or user requests changes.
- **Judge Agent** — Evaluates the draft on age-appropriateness, engagement, pacing, and moral clarity. Uses a deterministic Flesch-Kincaid Grade Level score to ground its evaluation. Returns a score (1-10) and actionable feedback in JSON format.

### Key Design Decisions

- **Flesch-Kincaid Reading Level** — A deterministic readability metric is calculated and injected into the Judge's prompt, ensuring evaluations are grounded in measurable data rather than purely subjective LLM judgment.
- **Fail-Closed Error Handling** — If the Judge's JSON output fails to parse, the system defaults to a score of 0 (forcing a retry) rather than assuming success.
- **Aggressive Revision Prompting** — The revision prompt explicitly instructs the Storyteller to address each piece of feedback, preventing stale rewrites.
- **Human-in-the-Loop** — After the autonomous refinement loop, the user can request unlimited further changes before finalizing the story.

## Project Structure

```text
├── main.py              # Main application
├── requirements.txt     # Python dependencies
├── diagram.png          # System architecture diagram
├── README.md            # This file
└── .gitignore           # Git ignore rules
```
