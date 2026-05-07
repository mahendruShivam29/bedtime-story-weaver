import json
import logging
import os
import re
import sys
import textwrap
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from openai import OpenAI, OpenAIError

"""
Before submitting the assignment, describe here in a few sentences what you would have built next if you spent 2 more hours on this project:

If I had two more hours, I would implement a streaming interface to display the story generation in real-time, reducing perceived latency. I would also add a "Choose Your Own Adventure" mode where the story pauses at key plot points, allowing the child to make decisions that influence the next chapter. Furthermore, I'd integrate a text-to-speech (TTS) model like OpenAI's TTS to narrate the story, and perhaps DALL-E 3 to generate accompanying illustrations for each scene, creating a fully immersive multimodal bedtime story experience. Finally, I'd add a local SQLite database to save favorite stories and user profiles (e.g., child's name and favorite themes) for personalized continuity.
"""


class Colors:
    HEADER = "\033[95m"
    BLUE = "\033[94m"
    CYAN = "\033[96m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    ENDC = "\033[0m"
    BOLD = "\033[1m"


logger = logging.getLogger("bedtime_story_weaver")


def configure_logging() -> None:
    """Configure console logging for agent status and errors."""
    if logger.handlers:
        return

    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


configure_logging()

client: OpenAI | None = None


def get_client() -> OpenAI:
    """Create the OpenAI client only when it is first needed."""
    global client

    if client is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise OpenAIError(
                "Missing credentials. Please set the OPENAI_API_KEY environment variable."
            )
        client = OpenAI(api_key=api_key)

    return client


def calculate_reading_level(text: str) -> float:
    """
    Calculates the Flesch-Kincaid Grade Level to deterministically check age-appropriateness.
    Target for ages 5-10 is roughly Grade Level 1.0 to 5.0.
    """
    sentences = max(1, len(re.findall(r"[.!?]+", text)))
    words = re.findall(r"\b\w+\b", text)
    num_words = max(1, len(words))

    def count_syllables(word: str) -> int:
        word = word.lower()
        if len(word) <= 3:
            return 1
        word = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", word)
        word = re.sub(r"^y", "", word)
        syllables = len(re.findall(r"[aeiouy]{1,2}", word))
        return max(1, syllables)

    num_syllables = sum(count_syllables(word) for word in words)
    grade = 0.39 * (num_words / sentences) + 11.8 * (num_syllables / num_words) - 15.59
    return round(max(0.0, grade), 1)


def call_model(
    messages: List[Dict[str, str]],
    max_tokens: int = 2500,
    temperature: float = 0.7,
    response_format: Dict[str, str] | None = None,
) -> str:
    """Call the OpenAI API with robust error handling."""
    kwargs: Dict[str, Any] = {
        "model": "gpt-3.5-turbo",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if response_format:
        kwargs["response_format"] = response_format

    try:
        response = get_client().chat.completions.create(**kwargs)
        return response.choices[0].message.content or ""
    except OpenAIError as exc:
        logger.error("OpenAI API communication failed: %s", exc)
        print(
            f"{Colors.RED}\n[System Error] OpenAI API communication failed. "
            "Please check your API key, model access, and network connectivity."
            f"{Colors.ENDC}"
        )
        sys.exit(1)


def plan_story(user_input: str) -> str:
    """Generate a structured story outline based on user input."""
    logger.info("Planner: Brainstorming a magical story arc.")
    sys_prompt = (
        "You are an expert children's storyteller. The user will give you a prompt. "
        "Create a brief story outline for a bedtime story suitable for ages 5-10. "
        "Include: 1. Title, 2. Protagonist, 3. Setting, 4. Inciting Incident, 5. Climax, 6. Resolution & Moral."
    )
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": f"Story request: {user_input}"},
    ]
    return call_model(messages, temperature=0.8)


def draft_story(outline: str, previous_draft: str = "", feedback: str = "") -> str:
    """Draft or revise a story based on the outline and optional feedback."""
    if previous_draft and feedback:
        logger.info("Storyteller: Revising the story based on the judge's feedback.")
        sys_prompt = (
            "You are an expert children's author for ages 5-10. "
            "You previously wrote a draft, but the editor (judge) rejected it and provided feedback."
        )
        user_prompt = (
            f"Original Outline:\n{outline}\n\n"
            f"Previous Draft:\n{previous_draft}\n\n"
            f"Editor Feedback:\n{feedback}\n\n"
            "CRITICAL INSTRUCTION: You MUST explicitly address the editor's feedback. "
            "Do NOT return the same story. If they asked for simpler vocabulary, you must simplify it. "
            "If they asked for better pacing, adjust the story structure. Provide the completely revised story now."
        )
    else:
        logger.info("Storyteller: Writing the first draft of the story.")
        sys_prompt = (
            "You are an expert children's author for ages 5-10. "
            "Write a captivating, beautifully paced bedtime story based on the provided outline. "
            "Use sensory details, engaging dialogue, and age-appropriate vocabulary (Flesch-Kincaid Grade Level 1-5). "
            "Ensure the story has a clear beginning, middle, and end, and concludes with a comforting tone suitable for bedtime."
        )
        user_prompt = f"Please write the story based on this outline:\n{outline}"

    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
    ]
    return call_model(messages, temperature=0.7)


def judge_story(story: str) -> Dict[str, Any]:
    """Evaluate the story and provide a score with actionable feedback."""
    reading_level = calculate_reading_level(story)
    logger.info("Judge: Evaluating story with calculated reading grade level %.1f.", reading_level)

    sys_prompt = (
        "You are a strict but constructive editor for children's books (target audience: ages 5-10). "
        "Evaluate the provided story based on: "
        "1. Age appropriateness (vocabulary and themes) "
        "2. Engagement and wonder "
        "3. Pacing and flow "
        "4. Clarity of the moral/lesson "
        "Provide your evaluation in JSON format with two keys: "
        "'score' (an integer from 1 to 10), and 'feedback' (a string with specific actionable advice for improvement). "
        "If the score is 9 or 10, the feedback can be brief praise."
    )

    user_prompt = (
        f"Story to evaluate:\n{story}\n\n"
        f"[System Note: The calculated Flesch-Kincaid Grade Level for this text is {reading_level}. "
        "For ages 5-10, aim for a grade level between 1.0 and 5.0. If it is higher, demand simpler vocabulary.]"
    )

    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
    ]

    response = call_model(messages, temperature=0.2, response_format={"type": "json_object"})

    try:
        return json.loads(response)
    except json.JSONDecodeError:
        return {
            "score": 0,
            "feedback": "System Error: Judge failed to format output correctly. Please rewrite the story and ensure high quality.",
        }


def print_story(story: str) -> None:
    """Render the story in a readable console layout."""
    print(f"{Colors.GREEN}\n" + "=" * 70)
    print("HERE IS YOUR MAGICAL STORY")
    print("=" * 70 + f"{Colors.ENDC}\n")

    for paragraph in story.splitlines():
        if paragraph.strip():
            print(textwrap.fill(paragraph, width=70))
            print()

    print(f"{Colors.GREEN}" + "=" * 70 + f"{Colors.ENDC}")


def slugify_filename(value: str) -> str:
    """Convert a title into a filesystem-safe file stem."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()
    return slug[:50] or "bedtime_story"


def build_default_story_path(story: str) -> Path:
    """Build a default output path for a story export."""
    first_non_empty_line = next(
        (line.strip() for line in story.splitlines() if line.strip()),
        "bedtime story",
    )
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{slugify_filename(first_non_empty_line)}_{timestamp}.txt"
    return Path("stories") / filename


def save_story_to_file(story: str, path_text: str = "") -> Path:
    """Save the story to disk and return the created path."""
    story_path = Path(path_text).expanduser() if path_text.strip() else build_default_story_path(story)
    story_path.parent.mkdir(parents=True, exist_ok=True)
    story_path.write_text(story.strip() + "\n", encoding="utf-8")
    logger.info("Saved story to %s", story_path)
    return story_path


def prompt_to_save_story(story: str) -> None:
    """Offer to save the finished story to disk."""
    while True:
        try:
            save_choice = input(
                f"\n{Colors.BOLD}Would you like to save this story to a file?{Colors.ENDC}\n"
                "(Type 'yes' to save, or 'no' to finish): "
            ).strip().lower()
        except KeyboardInterrupt:
            logger.warning("Save prompt interrupted by user.")
            print(f"{Colors.YELLOW}\n[System] Save cancelled. Exiting cleanly.{Colors.ENDC}\n")
            return

        if save_choice in {"no", "n", "exit", "quit", "done"}:
            return

        if save_choice in {"yes", "y", "save"}:
            default_path = build_default_story_path(story)
            try:
                requested_path = input(
                    f"Enter a file path, or press Enter to use '{default_path}': "
                ).strip()
            except KeyboardInterrupt:
                logger.warning("Story save path prompt interrupted by user.")
                print(f"{Colors.YELLOW}\n[System] Save cancelled. Exiting cleanly.{Colors.ENDC}\n")
                return

            try:
                story_path = save_story_to_file(story, requested_path)
            except OSError as exc:
                logger.error("Failed to save story: %s", exc)
                print(f"{Colors.RED}\n[System Error] Could not save the story: {exc}{Colors.ENDC}\n")
                continue

            print(f"{Colors.GREEN}\n[System] Story saved to: {story_path}{Colors.ENDC}\n")
            return

        print("Please answer 'yes' or 'no'.")


def interactive_feedback_loop(story: str) -> str:
    """Allow the user to request changes to the final story."""
    while True:
        print_story(story)

        try:
            user_feedback = input(
                f"\n{Colors.BOLD}Would you like to change anything about this story?{Colors.ENDC}\n"
                "(Type 'no' or 'good' to finish, or type your requested changes): "
            )
        except KeyboardInterrupt:
            logger.warning("Interactive feedback loop interrupted by user.")
            print(f"{Colors.YELLOW}\n[System] Story editing interrupted. Keeping the current draft.{Colors.ENDC}\n")
            return story

        if user_feedback.lower().strip() in [
            "no",
            "good",
            "none",
            "nothing",
            "exit",
            "quit",
            "done",
            "perfect",
            "nope",
        ]:
            print(f"{Colors.HEADER}\nSweet dreams!{Colors.ENDC}\n")
            return story

        logger.info("Storyteller: Incorporating user feedback.")
        sys_prompt = (
            "You are an expert children's author. The user read your story and has requested some changes. "
            "Rewrite the story to seamlessly incorporate the user's feedback while keeping it appropriate for ages 5-10."
        )
        messages = [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": f"Current Story:\n{story}\n\nUser Feedback:\n{user_feedback}\n\nPlease provide the updated story.",
            },
        ]
        story = call_model(messages, temperature=0.7)


def main() -> int:
    try:
        print(f"{Colors.HEADER}{Colors.BOLD}Welcome to the Magical Bedtime Story Weaver!{Colors.ENDC}")
        user_input = input(
            "What kind of story do you want to hear?\n"
            "(e.g., 'A story about a brave toaster', 'A space adventure with a cat'): "
        )

        if not user_input.strip():
            user_input = "A story about a girl named Alice and her best friend Bob, who happens to be a cat."
            print(f"No input detected. Using default: '{user_input}'")

        outline = plan_story(user_input)
        draft = draft_story(outline)

        max_iterations = 2
        iteration = 0

        while iteration < max_iterations:
            evaluation = judge_story(draft)

            try:
                score = int(evaluation.get("score", 0))
            except (ValueError, TypeError):
                score = 0

            feedback = evaluation.get("feedback", "No feedback provided.")

            print(f"   {Colors.YELLOW}-> Judge Score: {score}/10{Colors.ENDC}")
            print(f"   {Colors.YELLOW}-> Judge Feedback: {feedback}{Colors.ENDC}")

            if score >= 9:
                print(f"   {Colors.GREEN}-> Judge is satisfied! The story is ready.{Colors.ENDC}")
                break

            print(f"   {Colors.RED}-> Score is below 9. Sending back to the Storyteller for revisions...{Colors.ENDC}")
            draft = draft_story(outline, previous_draft=draft, feedback=feedback)
            iteration += 1

        if iteration == max_iterations:
            print(f"\n{Colors.YELLOW}[System] Maximum revisions reached. Proceeding with the best version.{Colors.ENDC}")

        final_story = interactive_feedback_loop(draft)
        prompt_to_save_story(final_story)
        return 0
    except KeyboardInterrupt:
        logger.warning("Application interrupted by user.")
        print(f"{Colors.YELLOW}\n[System] Session cancelled. Exiting cleanly.{Colors.ENDC}\n")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
