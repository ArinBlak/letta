import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from letta.agents.letta_agent import LettaAgent
from letta.schemas.enums import MessageRole, ProviderType
from letta.schemas.letta_message_content import TextContent
from letta.schemas.message import Message
from letta.schemas.continual_learning import Aggressiveness
from letta.services.continual_learning_service import (
    ContinualLearningConfig,
    LearningReport,
    run_continual_learning_cycle,
    refine_persona,
    extract_skill,
    consolidate_knowledge,
)
from letta.schemas.block import Block
from letta.schemas.llm_config import LLMConfig
from letta.schemas.user import User


@pytest.fixture
def mock_agent():
    agent = MagicMock(spec=LettaAgent)

    # Mock Memory
    agent.memory = MagicMock()

    persona_block = Block(label="persona", value="I am an AI agent.")
    human_block = Block(label="human", value="User likes Python.")

    def get_block(label):
        if label == "persona":
            return persona_block
        if label == "human":
            return human_block
        raise KeyError(label)

    agent.memory.get_block.side_effect = get_block

    # Mock LLM Config
    agent.agent_state = MagicMock()
    agent.agent_state.llm_config = LLMConfig(
        model="gpt-4",
        model_endpoint_type=ProviderType.openai,
        model_endpoint="https://api.openai.com/v1",
        context_window=8192,
    )
    agent.agent_state.id = "agent-test-123"
    agent.agent_state.organization_id = "org-test-123"
    agent.agent_state.learning_cycle_count = 0
    agent.agent_state.embedding_config = None
    agent.user = User(id="user-00000000-0000-4000-8000-000000000000", name="test-user")

    return agent


@pytest.fixture
def mock_messages():
    return [
        Message(role=MessageRole.user, content=[TextContent(text="I prefer short answers. I am building in React.")]),
        Message(role=MessageRole.assistant, content=[TextContent(text="Understood. I will keep it brief.")]),
        Message(role=MessageRole.tool, name="search_web", content=[TextContent(text='{"query": "React patterns"}')]),
        Message(role=MessageRole.tool, name="read_file", content=[TextContent(text='{"path": "package.json"}')]),
    ]


def _mock_db_registry():
    """Create a mock db_registry that returns no existing learning events (rate-limit passes)."""
    mock_registry = MagicMock()
    mock_session = AsyncMock()

    # Mock the result of querying learning events (empty result for rate limit check)
    mock_result = MagicMock()
    mock_result.scalars.return_value.all.return_value = []
    mock_session.execute.return_value = mock_result

    # Make async_session return an async context manager
    mock_session.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = AsyncMock(return_value=False)
    mock_session.commit = AsyncMock()
    mock_session.add = MagicMock()

    mock_registry.async_session.return_value = mock_session
    return mock_registry


@pytest.mark.asyncio
async def test_continual_learning_dry_run(mock_agent, mock_messages):
    config = ContinualLearningConfig(
        min_conversations_before_refine=2,
        dry_run=True,
        aggressiveness=Aggressiveness.HIGH,
        persona_drift_threshold=0.0,
    )

    mock_registry = _mock_db_registry()

    # Patch at the source module since the service uses `from letta.server.db import db_registry` locally
    with patch("letta.services.continual_learning_service.LLMClient") as MockLLMClient, \
         patch("letta.server.db.db_registry", mock_registry):
        mock_client = AsyncMock()
        MockLLMClient.create.return_value = mock_client

        # Response for refine_persona: must be valid JSON with "content" and "rationale"
        new_persona = "I am an AI agent. The user prefers short answers."
        mock_resp1 = MagicMock()
        mock_resp1.choices = [MagicMock()]
        mock_resp1.choices[0].message.content = json.dumps({
            "content": new_persona,
            "rationale": "User stated they prefer short answers."
        })

        # Response for extract_skill: JSON array of skills
        mock_resp2 = MagicMock()
        mock_resp2.choices = [MagicMock()]
        mock_resp2.choices[0].message.content = json.dumps([
            {
                "name": "React Search",
                "description": "Searching React patterns",
                "example_invocation": "search_web({'query': 'React'})",
                "status": "success",
            }
        ])

        # Response for consolidate_knowledge: valid JSON with "content" and "rationale"
        new_human = "User likes Python and React."
        mock_resp3 = MagicMock()
        mock_resp3.choices = [MagicMock()]
        mock_resp3.choices[0].message.content = json.dumps({
            "content": new_human,
            "rationale": "User mentioned building in React."
        })

        mock_client.convert_response_to_chat_completion.side_effect = [mock_resp1, mock_resp2, mock_resp3]
        mock_client.request_async_with_telemetry.return_value = {}

        report = await run_continual_learning_cycle(mock_agent, config, mock_messages)

        assert report is not None
        assert report.dry_run is True

        # Verify persona was analyzed but not written back (dry_run=True)
        assert report.persona_updates == new_persona
        mock_agent.memory.update_block_value.assert_not_called()

        # Verify skills
        assert len(report.extracted_skills) == 1
        assert report.extracted_skills[0]["name"] == "React Search"


@pytest.mark.asyncio
async def test_skip_on_insufficient_messages(mock_agent):
    config = ContinualLearningConfig(min_conversations_before_refine=10)
    messages = [Message(role=MessageRole.user, content=[TextContent(text="Hello")])]

    report = await run_continual_learning_cycle(mock_agent, config, messages)

    assert len(report.skipped_reasons) > 0
    assert "Insufficient recent messages" in report.skipped_reasons[0]


@pytest.mark.asyncio
async def test_live_run_triggers_writes(mock_agent, mock_messages):
    config = ContinualLearningConfig(
        min_conversations_before_refine=1,
        dry_run=False,
        aggressiveness=Aggressiveness.HIGH,
        persona_drift_threshold=0.0,
    )

    mock_registry = _mock_db_registry()

    with patch("letta.services.continual_learning_service.LLMClient") as MockLLMClient, \
         patch("letta.server.db.db_registry", mock_registry):
        mock_client = AsyncMock()
        MockLLMClient.create.return_value = mock_client

        # Response for refine_persona: valid JSON
        mock_resp_persona = MagicMock()
        mock_resp_persona.choices = [MagicMock()]
        mock_resp_persona.choices[0].message.content = json.dumps({
            "content": "New Persona Block",
            "rationale": "Updated persona based on conversation."
        })

        # Response for extract_skill: empty array
        mock_resp_skills = MagicMock()
        mock_resp_skills.choices = [MagicMock()]
        mock_resp_skills.choices[0].message.content = "[]"

        # Response for consolidate_knowledge: valid JSON
        mock_resp_knowledge = MagicMock()
        mock_resp_knowledge.choices = [MagicMock()]
        mock_resp_knowledge.choices[0].message.content = json.dumps({
            "content": "New Human Block",
            "rationale": "Updated human knowledge."
        })

        mock_client.convert_response_to_chat_completion.side_effect = [
            mock_resp_persona,
            mock_resp_skills,
            mock_resp_knowledge,
        ]
        mock_client.request_async_with_telemetry.return_value = {}

        report = await run_continual_learning_cycle(mock_agent, config, mock_messages)

        # Persona rewrite and Human rewrite should be called
        assert mock_agent.memory.update_block_value.call_count == 2
        mock_agent.memory.update_block_value.assert_any_call("persona", "New Persona Block")
        mock_agent.memory.update_block_value.assert_any_call("human", "New Human Block")
