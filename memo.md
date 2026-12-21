run_priority

I found myself wondering how should I incoperate the reasoning? Output reasoning first then another message for classifying or

what you ask the model for and what the model actually sends back are two different things, and your code has to handle both.

So the non-live tests aren't testing your prompt at all. They test whether your parser holds up when the format breaks.

email_qa:

higher k (5 instead of 3) is what make it works