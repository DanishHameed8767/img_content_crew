#!/usr/bin/env python
import sys
import warnings

from img_content_gen.crew import ImgContentGen  # This is your @CrewBase class

warnings.filterwarnings("ignore", category=SyntaxWarning, module="pysbd")

# This main file is intended to be a way for you to run your
# crew locally, so refrain from adding unnecessary logic into this file.
# Replace with inputs you want to test with; it will automatically
# interpolate any tasks and agent information.

def run():
    image_url = input("Enter the image URL: ").strip()
    
    # Define the analysis prompt
    analysis_prompt = (
        "Analyze this image in detail. Describe exactly what is visible. "
        "Focus on concrete elements like objects, people, settings, colors, and style. "
        "Avoid making assumptions beyond what is visually evident."
    )
    
    inputs = {
        'image_url': image_url,
        'prompt': analysis_prompt  # Pass the prompt to the task
    }
    
    try:
        ImgContentGen().crew().kickoff(inputs=inputs)
    except Exception as e:
        print(f"An error occurred: {str(e)}")
        import traceback
        traceback.print_exc()


def train():
    """
    Train the crew for a given number of iterations.
    """
    image_url = input("Enter the image URL: ").strip()

    inputs = {
        "image_url": image_url
    }

    try:
        ImgContentGen().crew().train(n_iterations=int(sys.argv[1]), filename=sys.argv[2], inputs=inputs)
    except Exception as e:
        raise Exception(f"An error occurred while training the crew: {e}")


def replay():
    """
    Replay the crew execution from a specific task.
    """
    try:
        ImgContentGen().crew().replay(task_id=sys.argv[1])
    except Exception as e:
        raise Exception(f"An error occurred while replaying the crew: {e}")


def test():
    """
    Test the crew execution and return the results.
    """
    image_url = input("Enter the image URL for testing: ").strip()

    inputs = {
        "image_url": image_url
    }

    try:
        ImgContentGen().crew().test(n_iterations=int(sys.argv[1]), eval_llm=sys.argv[2], inputs=inputs)
    except Exception as e:
        raise Exception(f"An error occurred while testing the crew: {e}")


if __name__ == "__main__":
    run()
