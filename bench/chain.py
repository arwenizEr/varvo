"""Is a question a chain, an answer reached through another entity ("the capital of the country
where X was born")? Read from its words only: entity-type nouns and the clauses that link them."""
import re

TYPES = re.compile(r"\b(sport|country|nation|city|capital|continent|place|location|person|individual|author|creator|founder|partner|spouse|husband|wife|performer|director|manager|organi[sz]ation|company|religion|faith|language|position|genre|team|institution|government|ceo|chairperson|leader|head|broadcaster|manufacturer|employer|child|parent|dynasty|movement)\b", re.I)
LINKS = re.compile(r"\b(where|who|whose|which (?:he|she|they|it)|that (?:\w+ )?(?:founded|created|employs|plays?|played|belongs)|associated with|founded by|created by|played by|of the|'s)\b", re.I)


def chain(q):
    types = {m.group(1).lower() for m in TYPES.finditer(q)}
    return len(types) >= 2 and bool(LINKS.search(q))
