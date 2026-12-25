# name, prompt, reasoning effort
TESTS = (
 ('code-py', 'Write a Python class LRUCache with a time limit per entry, get, put, delete and len, using only the standard library, with type hints, docstrings and unittest tests. Reply with one code block.', 'low'),
 ('code-js', 'Write a dependency-free JavaScript function that parses CSV text with quoted fields, escaped quotes and embedded newlines into an array of objects, plus ten assertions. Reply with one code block.', 'low'),
 ('code-edit', "Rewrite this Python function to be iterative, add input checks and return the path as well as the cost, and reply with the full function only:\n\ndef cost(g, a, b, seen=()):\n    if a == b:\n        return 0\n    best = float('inf')\n    for n, w in g[a].items():\n        if n not in seen:\n            best = min(best, w + cost(g, n, b, seen + (a,)))\n    return best", 'low'),
 ('agent-json', 'Return only JSON: an array of 25 fictional servers with the keys name, cpu_cores, memory_gib, disks (array of size_gb and type) and tags.', 'low'),
 ('prose-explain', 'Explain how tides work to a curious twelve-year-old in about 350 words of plain prose.', 'low'),
 ('prose-story', 'Write a short story of about 400 words about a clockmaker who finds a letter inside an old clock.', 'low'),
 ('reason-math', 'How many positive integers below 1000 are divisible by neither 6 nor 10 but by 4? Show the reasoning and check it a second way.', 'high'),
 ('reason-debug', 'A web service answers in 40 ms alone and in 900 ms at 20 requests per second, while CPU is at 15 percent and the database shows 5 active connections. List the likely causes in order, and for each the one measurement that confirms or rules it out.', 'high'),
 ('prose-letter', 'Write a polite letter of about 250 words asking a landlord to repair a broken heating system.', 'low'),
)
