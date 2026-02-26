import json
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from letta.agents.letta_agent import LettaAgent
from letta.llm_api.llm_client import LLMClient
from letta.log import get_logger
from letta.schemas.enums import AgentType, MessageRole
from letta.schemas.letta_message_content import TextContent
from letta.schemas.llm_config import LLMConfig
from letta.schemas.message import Message

logger = get_logger(__name__)


def _extract_text_from_message(msg: Message) -> str:
    """Helper to safely extract string text from a Letta Message"""
    if not msg.content:
        return ""
    if isinstance(msg.content, str):
        return msg.content
    if isinstance(msg.content, list):
        return "".join([c.text for c in msg.content if isinstance(c, TextContent)])
    return ""

import difflib
from letta.schemas.continual_learning import Aggressiveness, ContinualLearningConfig, LearningReport

def check_aggressiveness(old_text: str, new_text: str, level: Aggressiveness) -> bool:
    if level == Aggressiveness.LOW:
        # Only appends
        return old_text.strip() in new_text.strip()
    elif level == Aggressiveness.MEDIUM:
        # Up to 20% rewrite
        ratio = difflib.SequenceMatcher(None, old_text, new_text).ratio()
        return ratio >= 0.8
    return True

def compute_semantic_similarity(old_text: str, new_text: str) -> float:
    old_words = old_text.split()
    new_words = new_text.split()
    return difflib.SequenceMatcher(None, old_words, new_words).ratio()

async def refine_persona(agent: LettaAgent, recent_messages: List[Message], config: ContinualLearningConfig) -> Optional[dict]:
    """
    Reads the agent's persona block and recent conversation history,
    asking the LLM to propose edits to its own persona based on user patterns or preferences.
    """
    assert "persona" in config.blocks_to_touch, "persona must be in blocks_to_touch to execute refine_persona"
    if "persona" not in config.blocks_to_touch:
        return None

    try:
        persona_block = agent.memory.get_block("persona")
    except KeyError:
        return None  # No persona block found

    current_persona = persona_block.value
    
    # We only take user and assistant messages for clarity
    filtered_messages = [m for m in recent_messages if m.role in (MessageRole.user, MessageRole.assistant)]
    transcript = "\n".join([f"{m.role.value.capitalize()}: {_extract_text_from_message(m)}" for m in filtered_messages if _extract_text_from_message(m)])

    if not transcript:
        return None

    prompt = f"""
You are an advanced Continual Learning AI component reviewing recent conversations.
Your objective is to update the agent's persona block to reflect newly learned preferences, rules, or behavioral adjustments observed in the user interacting with the agent.

Current Persona:
```
{current_persona}
```

Recent Conversational Transcript:
```
{transcript}
```

Instructions:
1. Identify any clear user preferences, feedback, or persistent patterns that the agent should adopt into its Persona.
2. Only make updates if you are confident (confidence > {config.confidence_threshold}).
3. Return your response as a JSON object containing exactly two keys: "rationale" (why you made this change) and "content" (the full new persona string). 
If no meaningful updates are needed, return an empty JSON object: {{}}
"""

    llm_client = LLMClient.create(
        provider_type=agent.agent_state.llm_config.model_endpoint_type,
        actor=agent.user,
    )

    request_data = llm_client.build_request_data(
        AgentType.letta_v1_agent, 
        [Message(role=MessageRole.user, content=[TextContent(text=prompt)])],
        agent.agent_state.llm_config, 
        tools=[]
    )
    
    response_data = await llm_client.request_async_with_telemetry(request_data, agent.agent_state.llm_config)
    response = await llm_client.convert_response_to_chat_completion(
        response_data,
        [Message(role=MessageRole.user, content=[TextContent(text=prompt)])],
        agent.agent_state.llm_config,
    )

    if response.choices and response.choices[0].message.content:
        content_str = response.choices[0].message.content.strip()
        try:
            if "```json" in content_str:
                content_str = content_str.split("```json")[1].split("```")[0].strip()
            elif "```" in content_str:
                content_str = content_str.replace("```", "").strip()
                
            parsed = json.loads(content_str)
            if not parsed or "content" not in parsed:
                return None
            
            new_persona = parsed["content"].strip()
            rationale = parsed.get("rationale", "")
            
            if new_persona and new_persona != current_persona:
                if not check_aggressiveness(current_persona, new_persona, config.aggressiveness):
                    return {"skipped_reason": f"Aggressiveness check failed for level {config.aggressiveness.value}"}
                
                similarity = compute_semantic_similarity(current_persona, new_persona)
                if similarity < config.persona_drift_threshold:
                    return {"skipped_reason": f"Persona drift threshold exceeded (similarity: {similarity:.2f} < {config.persona_drift_threshold})"}
                
                if not config.dry_run and not config.require_human_approval:
                    agent.memory.update_block_value("persona", new_persona)
                return {"content": new_persona, "rationale": rationale}
        except BaseException as e:
            logger.warning(f"Failed to parse refine_persona JSON: {e}")

    return None

async def extract_skill(agent: LettaAgent, recent_messages: List[Message], config: ContinualLearningConfig) -> List[Dict[str, str]]:
    """
    Scans recent tool-call sequences that ended in success,
    packages the pattern as a named skill entry.
    """
    # For a v0.1: just looking for tools invoked during the transcript
    filtered_messages = [m for m in recent_messages if m.role == MessageRole.tool]
    if not filtered_messages:
        return []

    # This is a naive implementation for v0.1: we just prompt the LLM if any tool calls appear successful
    # In a full version, we'd actually inspect standard tool success logs or sequences
    prompt = """
You are a Continual Learning AI inspecting recent tool-call usages.
Review the following tool-call logs. If you see a sequence of tool calls that solves a distinct and potentially reusable task for the user, package it as a new distinct "Skill".
Also determine whether the sequence's ultimate outcome was a "success" or "failure".

Return a JSON array of extracted skills, each containing exactly four keys: "name", "description", "example_invocation", and "status" (must be "success" or "failure").
If no new distinct patterns exist, return an empty array []. Must return valid JSON.
"""

    llm_client = LLMClient.create(
        provider_type=agent.agent_state.llm_config.model_endpoint_type,
        actor=agent.user,
    )

    # Convert tool message values
    tool_sequence_str = "\n".join([f"Tool {getattr(m, 'name', 'unknown')} returned {_extract_text_from_message(m)}" for m in filtered_messages])

    full_prompt = f"{prompt}\nTool Executions:\n{tool_sequence_str}"
    
    request_data = llm_client.build_request_data(
        AgentType.letta_v1_agent, 
        [Message(role=MessageRole.user, content=[TextContent(text=full_prompt)])],
        agent.agent_state.llm_config, 
        tools=[]
    )
    
    response_data = await llm_client.request_async_with_telemetry(request_data, agent.agent_state.llm_config)
    response = await llm_client.convert_response_to_chat_completion(
        response_data,
        [Message(role=MessageRole.user, content=[TextContent(text=full_prompt)])],
        agent.agent_state.llm_config,
    )

    extracted = []
    if response.choices and response.choices[0].message.content:
        content = response.choices[0].message.content.strip()
        try:
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.replace("```", "").strip()

            parsed = json.loads(content)
            if isinstance(parsed, list):
                extracted = parsed
            
            from letta.schemas.continual_learning import SkillScope
            if config.skill_scope == SkillScope.ORG and not config.dry_run and len(extracted) > 0:
                from letta.server.db import db_registry
                from letta.orm.skill_library import SkillLibrary as ORMSkillLibrary
                
                embeddings = None
                if agent.agent_state.embedding_config:
                    try:
                        embedding_client = LLMClient.create(
                            provider_type=agent.agent_state.embedding_config.embedding_endpoint_type,
                            actor=agent.user,
                        )
                        texts_to_embed = [s.get("description", "") + "\n" + s.get("example_invocation", "") for s in extracted]
                        embeddings = await embedding_client.request_embeddings(
                            inputs=texts_to_embed,
                            embedding_config=agent.agent_state.embedding_config
                        )
                    except Exception as emb_e:
                        logger.warning(f"Failed to generate embeddings for skills: {emb_e}")
                
                async with db_registry.async_session() as session:
                    from sqlalchemy import select
                    stmt = select(ORMSkillLibrary).where(ORMSkillLibrary.organization_id == agent.agent_state.organization_id)
                    res = await session.execute(stmt)
                    existing_skills = res.scalars().all()
                    
                    import numpy as np
                    
                    for i, s in enumerate(extracted):
                        emb = embeddings[i] if embeddings and i < len(embeddings) else None
                        status = s.get("status", "success")
                        
                        best_match = None
                        best_score = -1
                        if emb is not None:
                            emb_np = np.array(emb, dtype=float)
                            norm_emb = np.linalg.norm(emb_np)
                            if norm_emb > 0:
                                for es in existing_skills:
                                    if es.embedding is not None and len(es.embedding) > 0:
                                        es_emb_np = np.array(es.embedding, dtype=float)
                                        norm_es = np.linalg.norm(es_emb_np)
                                        if norm_es > 0:
                                            score = np.dot(emb_np, es_emb_np) / (norm_emb * norm_es)
                                            if score > best_score:
                                                best_score = score
                                                best_match = es
                        
                        if best_match and best_score > 0.85:
                            best_match.usage_count += 1
                            if status == "failure":
                                best_match.avg_success_rate = max(0.0, best_match.avg_success_rate - 0.1)
                            else:
                                best_match.avg_success_rate = min(1.0, best_match.avg_success_rate + 0.05)
                        else:
                            if status == "success":
                                skill_record = ORMSkillLibrary(
                                    organization_id=agent.agent_state.organization_id,
                                    name=s.get("name", "Unknown Skill"),
                                    description=s.get("description", ""),
                                    example_invocation=s.get("example_invocation", ""),
                                    source_agent_id=agent.agent_state.id,
                                    embedding=emb,
                                    usage_count=1,
                                    avg_success_rate=1.0
                                )
                                session.add(skill_record)
                                existing_skills.append(skill_record)
                    await session.commit()
                    
        except BaseException as e:
            logger.warning(f"Failed to parse extract_skill JSON logic: {e}")

    return extracted

async def consolidate_knowledge(agent: LettaAgent, recent_messages: List[Message], config: ContinualLearningConfig) -> Optional[dict]:
    """
    Reads recent conversational facts against a target block (e.g. human), 
    rewrites the block to reflect new stable facts.
    """
    assert "human" in config.blocks_to_touch, "human must be in blocks_to_touch to execute consolidate_knowledge"
    if "human" not in config.blocks_to_touch:
        return None

    try:
        human_block = agent.memory.get_block("human")
    except KeyError:
        return None

    current_human = human_block.value
    filtered_messages = [m for m in recent_messages if m.role in (MessageRole.user, MessageRole.assistant)]
    transcript = "\n".join([f"{m.role.value.capitalize()}: {_extract_text_from_message(m)}" for m in filtered_messages if _extract_text_from_message(m)])

    if not transcript:
        return None

    prompt = f"""
You are an advanced Continual Learning AI component reviewing recent conversations.
Your objective is to update the 'human' knowledge block with new, deduplicated facts.

Current Human Knowledge block:
```
{current_human}
```

Recent Conversational Transcript:
```
{transcript}
```

Instructions:
1. Extract any new, concrete facts about the human user.
2. If the fact overlaps with or contradicts an old fact, update the old fact gracefully. Deduplicate facts.
3. Keep the output incredibly concise.
4. Return your response as a JSON object containing exactly two keys: "rationale" (why you made this change) and "content" (the full new human string). 
If no meaningful updates are needed, return an empty JSON object: {{}}
"""

    llm_client = LLMClient.create(
        provider_type=agent.agent_state.llm_config.model_endpoint_type,
        actor=agent.user,
    )

    request_data = llm_client.build_request_data(
        AgentType.letta_v1_agent, 
        [Message(role=MessageRole.user, content=[TextContent(text=prompt)])],
        agent.agent_state.llm_config, 
        tools=[]
    )
    
    response_data = await llm_client.request_async_with_telemetry(request_data, agent.agent_state.llm_config)
    response = await llm_client.convert_response_to_chat_completion(
        response_data,
        [Message(role=MessageRole.user, content=[TextContent(text=prompt)])],
        agent.agent_state.llm_config,
    )

    if response.choices and response.choices[0].message.content:
        content_str = response.choices[0].message.content.strip()

        try:
            if "```json" in content_str:
                content_str = content_str.split("```json")[1].split("```")[0].strip()
            elif "```" in content_str:
                content_str = content_str.replace("```", "").strip()

            parsed = json.loads(content_str)
            if not parsed or "content" not in parsed:
                return None
            
            new_human = parsed["content"].strip()
            rationale = parsed.get("rationale", "")

            if new_human and new_human != current_human:
                if not check_aggressiveness(current_human, new_human, config.aggressiveness):
                    return {"skipped_reason": f"Aggressiveness check failed for level {config.aggressiveness.value}"}

                if not config.dry_run and not config.require_human_approval:
                    agent.memory.update_block_value("human", new_human)
                return {"content": new_human, "rationale": rationale}
        except BaseException as e:
            logger.warning(f"Failed to parse consolidate_knowledge JSON: {e}")

    return None

async def run_continual_learning_cycle(agent: LettaAgent, config: ContinualLearningConfig, recent_messages: List[Message]) -> LearningReport:
    """
    Main orchestrator for a Continual Learning Cycle.
    1. refine_persona
    2. extract_skill
    3. consolidate_knowledge
    """
    report = LearningReport(dry_run=config.dry_run)

    if len(recent_messages) < config.min_conversations_before_refine:
        report.skipped_reasons.append(
            f"Insufficient recent messages (found {len(recent_messages)}, required {config.min_conversations_before_refine})"
        )
        return report

    from letta.server.db import db_registry
    from letta.orm.learning_event import LearningEvent as ORMLearningEvent
    from letta.schemas.continual_learning import LearningEvent
    from sqlalchemy import select
    from datetime import datetime, timezone, timedelta
    
    agent_id = agent.agent_state.id
    
    # Rate limit check
    async with db_registry.async_session() as session:
        yesterday = datetime.now(timezone.utc) - timedelta(days=1)
        # Assuming created_at is datetime in the ORM. If string, we'd need to cast or just let the app layer do logic. We'll use naive query count.
        stmt = select(ORMLearningEvent).where(
            ORMLearningEvent.agent_id == agent_id,
            ORMLearningEvent.created_at >= yesterday.replace(tzinfo=None) # ORM uses naive UTC in letta
        )
        res = await session.execute(stmt)
        cycles_last_24h = len(set(ev.cycle_number for ev in res.scalars().all()))
        if cycles_last_24h >= config.max_cycles_per_day:
            report.skipped_reasons.append(f"Rate limit exceeded: max {config.max_cycles_per_day} cycles per day.")
            return report

    learning_events_to_save = []
    cycle_number = (agent.agent_state.learning_cycle_count or 0) + 1

    def create_event(task, before, after, rationale):
        return LearningEvent(
            agent_id=agent_id,
            cycle_number=cycle_number,
            task=task,
            before_snapshot=before,
            after_snapshot=after,
            rationale=rationale,
            was_applied=not config.dry_run and not config.require_human_approval
        )

    # 1. Refine Persona
    try:
        try:
             before_persona = agent.memory.get_block("persona").value
        except Exception:
             before_persona = ""
             
        persona_updates_dict = await refine_persona(agent, recent_messages, config)
        if persona_updates_dict:
            if "skipped_reason" in persona_updates_dict:
                report.skipped_reasons.append(f"refine_persona skipped: {persona_updates_dict['skipped_reason']}")
            else:
                report.persona_updates = persona_updates_dict["content"]
                learning_events_to_save.append(create_event(
                    "refine_persona", before_persona, persona_updates_dict["content"], persona_updates_dict["rationale"]
                ))
        else:
            report.skipped_reasons.append("No persona refinements were deemed necessary by the LLM.")
    except BaseException as e:
        logger.error(f"Error during refine_persona: {e}")
        report.skipped_reasons.append(f"refine_persona failed: {str(e)}")

    # 2. Extract Skills
    try:
        skills = await extract_skill(agent, recent_messages, config)
        report.extracted_skills = skills
        if skills:
            # We treat all extracted skills as one event for the cycle
            learning_events_to_save.append(create_event(
                "extract_skill", "[]", json.dumps(skills), "Identified new tool patterns from executed logs."
            ))
        else:
            report.skipped_reasons.append("No new skills extracted from tool executions.")
    except BaseException as e:
        logger.error(f"Error during extract_skill: {e}")
        report.skipped_reasons.append(f"extract_skill failed: {str(e)}")

    # 3. Consolidate Knowledge
    try:
        try:
            before_human = agent.memory.get_block("human").value
        except Exception:
            before_human = ""
            
        knowledge_dict = await consolidate_knowledge(agent, recent_messages, config)
        if knowledge_dict:
            if "skipped_reason" in knowledge_dict:
                report.skipped_reasons.append(f"consolidate_knowledge skipped: {knowledge_dict['skipped_reason']}")
            else:
                report.knowledge_consolidated = knowledge_dict["content"]
                learning_events_to_save.append(create_event(
                    "consolidate_knowledge", before_human, knowledge_dict["content"], knowledge_dict["rationale"]
                ))
        else:
            report.skipped_reasons.append("No new human knowledge required consolidation.")
    except BaseException as e:
        logger.error(f"Error during consolidate_knowledge: {e}")
        report.skipped_reasons.append(f"consolidate_knowledge failed: {str(e)}")

    if learning_events_to_save:
       async with db_registry.async_session() as session:
           for ev in learning_events_to_save:
               session.add(ORMLearningEvent(**ev.model_dump()))
           await session.commit()
       
       try:
           from letta.services.webhook_service import WebhookService
           webhook_service = WebhookService()
           await webhook_service.notify_learning_cycle_complete(agent_id, cycle_number, len(learning_events_to_save))
       except Exception as we:
           logger.error(f"Failed to send webhook: {we}")
           
    return report
