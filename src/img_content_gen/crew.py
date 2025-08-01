# img_content_gen.py

from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task
from crewai.agents.agent_builder.base_agent import BaseAgent
from typing import List
from .tools.vision_analysis_tool import VisionAnalysisTool

@CrewBase
class ImgContentGen():
    """ImgContentGen crew"""

    agents: List[BaseAgent]
    tasks: List[Task]

    @agent
    def image_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config['image_analyst'],
            tools=[VisionAnalysisTool()],
            verbose=True,
            max_iter=5,
            llm=None 
        )

    @agent
    def marketing_strategist(self) -> Agent:
        return Agent(
            config=self.agents_config['marketing_strategist'], 
            verbose=True
        )

    @task
    def image_description_task(self) -> Task:
        return Task(
            description=(
                "Analyze the image at {image_url} using the Vision Analysis Tool. "
                "Provide a detailed description of the visual content including: "
                "1. Main subjects and objects "
                "2. Colors and style "
                "3. Atmosphere and emotional impression"
            ),
            expected_output="A comprehensive image description in markdown format",
            tools=[VisionAnalysisTool()],
            agent=self.image_analyst(),
            context=[],
            output_file="image_description.md"
        )

    @task
    def ad_copy_generation_task(self) -> Task:
        return Task(
            config=self.tasks_config['ad_copy_generation_task'],
            context=[self.image_description_task()],
            output_file='generated_ad.md'
    )

    @crew
    def crew(self) -> Crew:
        """Creates the ImgContentGen crew"""
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True
        )
