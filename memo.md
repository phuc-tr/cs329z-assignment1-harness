run_priority

I found myself wondering how should I incoperate the reasoning? Output reasoning first then another message for classifying or

what you ask the model for and what the model actually sends back are two different things, and your code has to handle both.

So the non-live tests aren't testing your prompt at all. They test whether your parser holds up when the format breaks.

email_qa:
I made a simple: if enough context reply with [QUERY]. Otherwise answer. It doesn't see the history.
higher k (5 instead of 3) is what make it works

I tried to validate JSON, Claude suggested me to use jsonschema.validate
Feed the error messages back to the tool results so that the model can see. For instance, unknow tools, JSOn errors.

There are many ways to stop the agent loop:
- Max turns
- 3 malformed respones in a row
- Budget
- None should raise Exception

search_docs: 7 of 20, then passing
- Problem: the model said "I'll look that up" but called no tool.
- Count: 7 of 8 correct when it searched, 0 of 12 when it didn't. So search was fine.
- Fix: a system prompt saying who the agent is and when to use tools.

Who decided:
- Me: "I will / I need" examples (small help), one extra turn (failed, reverted), stepping back to look at the big picture.
- Claude: the count and the system prompt that fixed it (I approved), extra rules (failed, reverted), and the problem 8 and 9 code and design.

Claude's view: the system prompt was probably the main fix, but it is only one passing run. An "I'll look" or empty reply still counts as done.
