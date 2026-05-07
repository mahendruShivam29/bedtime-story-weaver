import os
import json
import sys
import re
import textwrap
from typing import Dict, Any, List
from openai import OpenAI, OpenAIError

"""
Before submitting the assignment, describe here in a few sentences what you would have built next if you spent 2 more hours on this project:

If I had two more hours, I would implement a streaming interface to display the story generation in real-time, reducing perceived latency. I would also add a "Choose Your Own Adventure" mode where the story pauses at key plot points, allowing the child to make decisions that influence the next chapter. Furthermore, I'd integrate a text-to-speech (TTS) model like OpenAI's TTS to narrate the story, and perhaps DALL-E 3 to generate accompanying illustrations for each scene, creating a fully immersive multimodal bedtime story experience. Finally, I'd add a local SQLite database to save favorite stories and user profiles (e.g., child's name and favorite themes) for personalized continuity.
"""

# ANSI escape codes for a polished terminal UI
class Colors:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'

# Initialize the modern OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def calculate_reading_level(text: str) -> float:
    """
    Calculates the Flesch-Kincaid Grade Level to deterministically check age-appropriateness.
    Target for ages 5-10 is roughly Grade Level 1.0 to 5.0.
    """
    # Count sentences (split by . ! ?)
    sentences = max(1, len(re.findall(r'[.!?]+', text)))
    
    # Count words
    words = re.findall(r'\b\w+\b', text)
    num_words = max(1, len(words))
    
    # Count syllables (heuristic approach without external libraries)
    def count_syllables(word: str) -> int:
        word = word.lower()
        if len(word) <= 3:
            return 1
        word = re.sub(r'(?:[^laeiouy]es|ed|[^laeiouy]e)$', '', word)
        word = re.sub(r'^y', '', word)
        syllables = len(re.findall(r'[aeiouy]{1,2}', word))
        return max(1, syllables)

    num_syllables = sum(count_syllables(w) for w in words)
    
    # Flesch-Kincaid Grade Level Formula
    grade = 0.39 * (num_words / sentences) + 11.8 * (num_syllables / num_words) - 15.59
    return round(max(0.0, grade), 1)

def call_model(messages: List[Dict[str, str]], max_tokens=2500, temperature=0.7, response_format=None) -> str:
    """Helper function to call the OpenAI API with robust error handling."""
    kwargs = {
        "model": "gpt-3.5-turbo",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if response_format:
        kwargs["response_format"] = response_format
        
    try:
        resp = client.chat.completions.create(**kwargs)
        return resp.choices[0].message.content or ""
    except OpenAIError as e:
        print(f"{Colors.RED}\n[System Error] OpenAI API communication failed: {e}{Colors.ENDC}")
        sys.exit(1)  # Graceful exit on critical API failure

def plan_story(user_input: str) -> str:
    """Generates a structured story outline based on user input."""
    print(f"{Colors.CYAN}\n[Agent: Planner] 📝 Brainstorming a magical story arc...{Colors.ENDC}")
    sys_prompt = (
        "You are an expert children's storyteller. The user will give you a prompt. "
        "Create a brief story outline for a bedtime story suitable for ages 5-10. "
        "Include: 1. Title, 2. Protagonist, 3. Setting, 4. Inciting Incident, 5. Climax, 6. Resolution & Moral."
    )
    messages =[
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": f"Story request: {user_input}"}
    ]
    return call_model(messages, temperature=0.8)

def draft_story(outline: str, previous_draft: str = "", feedback: str = "") -> str:
    """Drafts or revises the story based on the outline and optional feedback."""
    if previous_draft and feedback:
        print(f"{Colors.BLUE}\n[Agent: Storyteller] ✍️ Revising the story based on the Judge's feedback...{Colors.ENDC}")
        sys_prompt = (
            "You are an expert children's author for ages 5-10. "
            "You previously wrote a draft, but the editor (judge) rejected it and provided feedback."
        )
        # Aggressive prompt to ensure the LLM actually implements the feedback
        user_prompt = (
            f"Original Outline:\n{outline}\n\n"
            f"Previous Draft:\n{previous_draft}\n\n"
            f"Editor Feedback:\n{feedback}\n\n"
            f"CRITICAL INSTRUCTION: You MUST explicitly address the editor's feedback. "
            f"Do NOT return the same story. If they asked for simpler vocabulary, you must simplify it. "
            f"If they asked for better pacing, adjust the story structure. Provide the completely revised story now."
        )
    else:
        print(f"{Colors.BLUE}\n[Agent: Storyteller] ✍️ Writing the first draft of the story...{Colors.ENDC}")
        sys_prompt = (
            "You are an expert children's author for ages 5-10. "
            "Write a captivating, beautifully paced bedtime story based on the provided outline. "
            "Use sensory details, engaging dialogue, and age-appropriate vocabulary (Flesch-Kincaid Grade Level 1-5). "
            "Ensure the story has a clear beginning, middle, and end, and concludes with a comforting tone suitable for bedtime."
        )
        user_prompt = f"Please write the story based on this outline:\n{outline}"

    messages =[
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt}
    ]
    return call_model(messages, temperature=0.7)

def judge_story(story: str) -> Dict[str, Any]:
    """Evaluates the story and provides a score and actionable feedback."""
    # Calculate reading level deterministically to ground the LLM Judge
    reading_level = calculate_reading_level(story)
    
    print(f"{Colors.YELLOW}\n[Agent: Judge] ⚖️ Evaluating story... (Calculated Reading Grade Level: {reading_level}){Colors.ENDC}")
    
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
    
    # Inject the deterministic reading level into the prompt to guide the Judge
    user_prompt = (
        f"Story to evaluate:\n{story}\n\n"
        f"[System Note: The calculated Flesch-Kincaid Grade Level for this text is {reading_level}. "
        f"For ages 5-10, aim for a grade level between 1.0 and 5.0. If it is higher, demand simpler vocabulary.]"
    )
    
    messages =[
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt}
    ]
    
    # Using JSON response format for reliable programmatic parsing
    response = call_model(messages, temperature=0.2, response_format={"type": "json_object"})
    
    try:
        return json.loads(response)
    except json.JSONDecodeError:
        # FAIL-CLOSED: If the LLM breaks JSON format, force a retry by giving a score of 0.
        return {
            "score": 0, 
            "feedback": "System Error: Judge failed to format output correctly. Please rewrite the story and ensure high quality."
        }

def interactive_feedback_loop(story: str) -> str:
    """Allows the user to request changes to the final story (Human-in-the-loop)."""
    while True:
        print(f"{Colors.GREEN}\n" + "="*70)
        print("✨ HERE IS YOUR MAGICAL STORY ✨")
        print("="*70 + f"{Colors.ENDC}\n")
        
        # Use textwrap for beautiful, readable console output
        paragraphs = story.split('\n')
        for p in paragraphs:
            if p.strip():
                print(textwrap.fill(p, width=70))
                print()
                
        print(f"{Colors.GREEN}" + "="*70 + f"{Colors.ENDC}")
        
        user_feedback = input(f"\n{Colors.BOLD}Would you like to change anything about this story?{Colors.ENDC}\n(Type 'no' or 'good' to finish, or type your requested changes): ")
        
        if user_feedback.lower().strip() in['no', 'good', 'none', 'nothing', 'exit', 'quit', 'done', 'perfect', 'nope']:
            print(f"{Colors.HEADER}\nSweet dreams! 🌙{Colors.ENDC}\n")
            break
        else:
            print(f"{Colors.BLUE}\n[Agent: Storyteller] ✍️ Incorporating your feedback...{Colors.ENDC}")
            sys_prompt = (
                "You are an expert children's author. The user read your story and has requested some changes. "
                "Rewrite the story to seamlessly incorporate the user's feedback while keeping it appropriate for ages 5-10."
            )
            messages =[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"Current Story:\n{story}\n\nUser Feedback:\n{user_feedback}\n\nPlease provide the updated story."}
            ]
            story = call_model(messages, temperature=0.7)
            
    return story

def main():
    print(f"{Colors.HEADER}{Colors.BOLD}🌟 Welcome to the Magical Bedtime Story Weaver! 🌟{Colors.ENDC}")
    user_input = input(f"What kind of story do you want to hear?\n(e.g., 'A story about a brave toaster', 'A space adventure with a cat'): ")
    
    if not user_input.strip():
        user_input = "A story about a girl named Alice and her best friend Bob, who happens to be a cat."
        print(f"No input detected. Using default: '{user_input}'")

    # Step 1: Plan the story arc
    outline = plan_story(user_input)
    
    # Step 2: Draft the initial story
    draft = draft_story(outline)
    
    # Step 3: Autonomous Judge and Refine Loop (Max 2 iterations to save time/tokens)
    max_iterations = 2
    iteration = 0
    
    while iteration < max_iterations:
        evaluation = judge_story(draft)
        
        # Bulletproof type casting for LLM JSON outputs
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

    # Step 4: Present to user and allow interactive changes
    interactive_feedback_loop(draft)

if __name__ == "__main__":
    main()