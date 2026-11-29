from dotenv import load_dotenv
from langchain.agents import create_agent

from .models import model
from .prompt import EXTRACT_IMPORTANT_PARTS_PROMPT, EVALUATE_MOMENTS_PROMPT, REFINE_BOUNDARY_PROMPT
from .objects import ImportantMomentsList, EvaluatedMomentsList, RefinedBoundary

load_dotenv()

agent = create_agent(
    model=model,
    tools=[],
    system_prompt=EXTRACT_IMPORTANT_PARTS_PROMPT,
    response_format=ImportantMomentsList,
    debug=True,
)

evaluator_agent = create_agent(
    model=model,
    tools=[],
    system_prompt=EVALUATE_MOMENTS_PROMPT,
    response_format=EvaluatedMomentsList,
    debug=True,
)

refiner_agent = create_agent(
    model=model,
    tools=[],
    system_prompt=REFINE_BOUNDARY_PROMPT,
    response_format=RefinedBoundary,
    debug=True,
)