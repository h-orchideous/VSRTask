"""Prompt components for batch memory edits."""

CLIP_FRAMES = 64

_EDIT_RULES = """Maintain ONE evolving memory of the whole video. A clip boundary is not an event boundary.
Return a decision, a specific comparison, and the edits needed to that memory. Omitted records
are preserved automatically. Do not list everything visible again.
This is the only viewing. Use the absolute frames cited in the evidence.

Compare across levels:
- Overall narrative: global_summary is ONE account of the video from the beginning through now.
  Initialize it on first viewing. If the storyline advances, return its complete revised text,
  preserving earlier phases and their order. Otherwise return "". Never output a clip-only summary.
- Scene: reuse stable names for the same place. Describe its layout when new or corrected.
  A new viewpoint of the same room alone does not warrant an update. Each scene owns two
  parallel records: events (what happened) and entities (who or what is present and in what state).
  Never create a global entity table or copy an entity list into an event.
- Events: follow actions and interactions over time, including their onset, progression,
  turning points and outcomes. An interaction can change meaning even with the same people
  and objects. For the same continuing activity with meaningful new evidence, REUSE its exact
  event ID in the same scene and rewrite the event text to include both earlier and new facts.
  If only an object's position or state needs updating, edit its scene's entity record alone.
  If only the activity advances, edit the event alone. Update both when both have changed.
  An event summarizes a whole episode. Start a new event only for a distinct episode.
  Within an event, use phases for meaningful subevents or turning points, not for each camera
  motion. Use stable phase names to revise their summaries in place. Omit unchanged phases.
  A simple event needs no phases. Unchanged views need no edit.
- Entities: compare previously recorded people and objects with current visual evidence.
  Give each entity a distinguishing description of its identity and appearance. Preserve specific
  recognizable features and names when supported, even for briefly visible objects. Use an empty
  description when unchanged. Keep changing locations, states and interactions in dated observations.
  Entity keys are local to each scene. Reuse a key for the same instance on revisiting that scene.
  Matching keys across scenes do not imply identity. If visual continuity clearly establishes the
  same instance across scenes, you may use a shared instance_id on those entities. Otherwise omit it.
  Record each changed fact at its first clear supporting frame. A stable fact visible across
  many frames needs ONE observation. Never enumerate frames. Preserve earlier states at
  their original times. Disappearance from view alone does not establish a physical change.
  Avoid inferring unseen actions, agents or causes.

Choose one coverage label for the clip:
FULLY_COVERED: no meaningful new information, including an unchanged revisit.
CONFLICT: only ambiguous or conflicting evidence with no reliable update.
For either, return global_summary="", scenes={}.
PARTIALLY_COVERED: some information is already recorded, but specific facts need updating.
NOT_COVERED: initial memory or a substantially new situation.
For either update label, explain what is missing or changed and include the actual edits
in the same response. Initialize empty memory with the overall context, scene and dated evidence.
Never repeat a full inventory. Do not defer an update for another viewing.

You alone decide identity, continuity, event membership, coverage and changes.
Scene, phase and entity keys are stable IDs. Copy the EXACT key from memory for the same
instance even when its name or appearance changes. Use a distinct key for a different instance.
If uncertain, do not assert an identity match. The program will never guess or merge by name.
Return only records that need editing.
Put each event inside its scene's events list. Use its permanent ID to revise it, or e0, e1 etc. for NEW events.
Put dated observations under that scene's entities. Omit scene from observations.
Include event_id only for an explicit link to an event edited in the SAME scene in this response.
Omit event_id for standalone evidence. Never invent an event to attach an observation.
Use only CURRENT evidence frames in start_frame, end_frame and frame. The program preserves the original start of a revised event.
Use unique IDs within each scene. Every linked observation must fall within its event interval.
"""
MEMORY_EDIT_RULES = (_EDIT_RULES.replace("scenes={}.", "scenes={} and change_log=[].") +
                     "In change_log describe only confirmed changes with their evidence frame. Return [] if none.")
TIMELINE_EDIT_RULES = _EDIT_RULES

DECISION_HEAD = """{"coverage":"LABEL","reason":"specific comparison with previous memory",
"global_summary":"complete revised whole-video overview or empty string",
"""
CHANGE_FIELD = """"change_log":[{"frame":INTEGER,"change":"confirmed change compared with previous memory"}],
"""
SCENE_FIELD = """"scenes":{"scene name":{"description":"new or corrected layout, otherwise empty string",
"events":[{"id":"e0","start_frame":INTEGER,"end_frame":INTEGER,"event":"what happens",
"phases":{"phase name":{"start_frame":INTEGER,"end_frame":INTEGER,"summary":"subevent"}}}],
"entities":{"stable entity key":{"description":"identity and appearance or empty string","observations":[
{"frame":INTEGER,"event_id":"e0","aspect":"location",
"relation":"on","reference":"landmark"}]}}}}"""
DECISION_FORMAT = DECISION_HEAD + CHANGE_FIELD + SCENE_FIELD + """}
Replace name placeholders with stable names. Use absolute integer frames within [start, end].
Use one scene entry per place and one entity entry per instance per scene. Use one event entry per episode. For location give the spatial relation and landmark. For state, action or interaction
use that word for both aspect and relation, with the observed value as reference.
Use change_log=[] for initial memory or no confirmed changes. Use phases={} for no new subevents. Keep phase frames within their event.
Use global_summary="" without narrative progress. Inside each edited scene, use events=[] if no
event changed and entities={} if no entity changed. Omit event_id on independent observations.
Use scenes={} if no scene needs edits.
Use this exact order: coverage, reason, global_summary, change_log, scenes.
End the response immediately after closing scenes and the root object. Never use a field name as a place.
Return one JSON object."""
