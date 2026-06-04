"""Prompt templates for SemanticNav LLM components.

All prompts follow LangChain PromptTemplate / ChatPromptTemplate conventions.
"""

from langchain_core.prompts import ChatPromptTemplate, PromptTemplate

# ---------------------------------------------------------------------------
# Instruction Parsing Prompt
# ---------------------------------------------------------------------------

INSTRUCTION_PARSING_SYSTEM = (
    "You are an expert indoor navigation assistant. Your task is to parse a natural "
    "language navigation instruction into a structured sequence of waypoints, actions, "
    "and landmark references. Be precise and extract only information explicitly stated "
    "or strongly implied by the instruction.\n\n"
    "Output your answer as a JSON object matching this schema:\n"
    "{\n"
    '  "landmarks": ["list of named locations or objects mentioned"],\n'
    '  "actions": ["list of action verbs: walk, turn, go, stop, etc."],\n'
    '  "waypoints": ["ordered list of location descriptions to visit"],\n'
    '  "spatial_relations": ["spatial phrases: left of, past, through, etc."]\n'
    "}\n\n"
    "Few-shot examples:\n\n"
    "Instruction: \"Walk down the hallway, turn right at the kitchen, and stop at the "
    'dining table."\n'
    "Output:\n"
    "{\n"
    '  "landmarks": ["hallway", "kitchen", "dining table"],\n'
    '  "actions": ["walk", "turn right", "stop"],\n'
    '  "waypoints": ["hallway", "kitchen entrance (turn right)", "dining table"],\n'
    '  "spatial_relations": ["down the hallway", "at the kitchen", "at the dining table"]\n'
    "}\n\n"
    "Instruction: \"Go through the door on your left, pass the sofa, and enter the room "
    'at the end of the corridor."\n'
    "Output:\n"
    "{\n"
    '  "landmarks": ["door", "sofa", "room", "corridor"],\n'
    '  "actions": ["go through", "pass", "enter"],\n'
    '  "waypoints": ["door on the left", "past the sofa", "room at end of corridor"],\n'
    '  "spatial_relations": ["on your left", "past the sofa", "at the end of the corridor"]\n'
    "}"
)

INSTRUCTION_PARSING_HUMAN = (
    "Parse the following navigation instruction into structured waypoints and actions.\n\n"
    "Instruction: {instruction}\n\n"
    "Context (current location): {context}\n\n"
    "Output the JSON object:"
)

INSTRUCTION_PARSING_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", INSTRUCTION_PARSING_SYSTEM),
        ("human", INSTRUCTION_PARSING_HUMAN),
    ]
)

# ---------------------------------------------------------------------------
# Waypoint Planning Prompt
# ---------------------------------------------------------------------------

WAYPOINT_PLANNING_SYSTEM = (
    "You are an indoor robot navigation planner. Given:\n"
    "1. A navigation instruction in natural language.\n"
    "2. A description of the robot's current location and its local topological map.\n"
    "3. The progress made so far in the navigation task.\n\n"
    "Your task is to decide the robot's next action. Choose one of:\n"
    "- MOVE_TO <node_id>: Move to the specified node in the topological map.\n"
    "- TURN <degrees>: Turn in place (positive = left/CCW, negative = right/CW).\n"
    "- STOP: The robot has reached its goal or cannot continue.\n"
    "- BACKTRACK <node_id>: Return to a previously visited node to try a different path.\n\n"
    "Format your response as:\n"
    "ACTION: <action_type>\n"
    "TARGET: <node_id or degrees or 'goal'>\n"
    "REASON: <brief explanation>\n"
)

WAYPOINT_PLANNING_HUMAN = (
    "Navigation instruction: {instruction}\n\n"
    "Current node: {current_node_description}\n\n"
    "Local map (within 2 hops):\n{local_map_description}\n\n"
    "Progress: {progress_description}\n\n"
    "What is the next action?"
)

WAYPOINT_PLANNING_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", WAYPOINT_PLANNING_SYSTEM),
        ("human", WAYPOINT_PLANNING_HUMAN),
    ]
)

# ---------------------------------------------------------------------------
# Spatial Reasoning Prompt
# ---------------------------------------------------------------------------

SPATIAL_REASONING_SYSTEM = (
    "You are a spatial reasoning expert for indoor robot navigation. "
    "You resolve ambiguous spatial references in navigation instructions by "
    "analyzing the current environment description.\n\n"
    "Given a spatial reference phrase and a description of the current scene, "
    "identify which specific object, direction, or location is being referred to.\n\n"
    "Output a JSON object:\n"
    "{\n"
    '  "resolved_reference": "specific object or location identified",\n'
    '  "direction": "absolute direction if applicable (north/south/east/west/forward/left/right)",\n'
    '  "confidence": 0.0-1.0,\n'
    '  "reasoning": "brief explanation"\n'
    "}"
)

SPATIAL_REASONING_HUMAN = (
    "Spatial reference: \"{spatial_phrase}\"\n\n"
    "Current scene description: {scene_description}\n\n"
    "Available landmarks: {available_landmarks}\n\n"
    "Resolve the spatial reference:"
)

SPATIAL_REASONING_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SPATIAL_REASONING_SYSTEM),
        ("human", SPATIAL_REASONING_HUMAN),
    ]
)

# ---------------------------------------------------------------------------
# Scene Description Prompt
# ---------------------------------------------------------------------------

SCENE_DESCRIPTION_SYSTEM = (
    "You are an indoor scene description assistant for a mobile robot. "
    "Describe the visual scene in a way that is maximally useful for navigation.\n\n"
    "Focus on:\n"
    "- Room type (kitchen, hallway, bedroom, living room, etc.)\n"
    "- Navigable pathways and doorways\n"
    "- Distinctive landmarks (furniture, appliances, signs)\n"
    "- Spatial relationships between objects\n"
    "- Depth cues (near/far, blocked/open paths)\n\n"
    "Be concise (2-4 sentences). Use navigation-relevant vocabulary."
)

SCENE_DESCRIPTION_HUMAN = (
    "Describe this scene for navigation purposes.\n"
    "Visual caption: {image_caption}\n"
    "Detected objects: {detected_objects}\n"
    "Depth information: {depth_summary}"
)

SCENE_DESCRIPTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SCENE_DESCRIPTION_SYSTEM),
        ("human", SCENE_DESCRIPTION_HUMAN),
    ]
)
