# AI Reflection - Phase II (AI-aided pair)

**Team Kangaroo** · **Angelina Das** (`K12503533`) 

> AI platform used- Claude, Gemini, ChatGpt

---

## 1. What was investigated

After Phase I showed that most errors involve upper-body garments (Shirt confused with T-shirt, Pullover and Coat), we asked one question: **why does the model make confident ("camouflaged") errors, and how do they differ from boundary errors and from correct predictions?** Our working hypothesis was that camouflaged errors are a distinct mechanism: they lack true-class evidence, resist ablation like correct predictions, and differ from other errors in how many channels they depend on. We tested it with five analyses: linear probes per layer, necessity vs sufficiency of channels, margin-matched ablation, training-image influence, and counterfactual edits.


## 2. How AI changed the process

I was able to learn about a lot of different approaches that can help look into and understand the models behavior. Although we had some background due to the course and our study program. Using AI to explore Explainable AI was quite insightful. 
It really sped up the debugging and code patching problem. Also it was easier to render more sophisticated visualisations. 
Breaking down our larger hypothesis into smaller problem statements and implementable code blocks allowed us to gain valuable insights. AI let us go from one hypothesis to five tests, seven visual designs and a label audit in a short time. 
It also helped us find directions we hadn't thought of, such as channel ablation, probes, and training-image influence.

I started with line plots and bar charts. then asked for something more sophisticated, and the redesigned views (margin-erosion ridgelines, probe barcodes, channel-evidence heatmaps, raincloud plots, a decision-plane map, and galleries of contradictory training images) show distributions and per-image structure that a mean line hides. The most persuasive figures were the galleries: seeing a tank top labelled "Shirt" makes things more clear. Richer figures are easier to over-read, so we paired each with a note on how to read it and what it cannot show. We also noticed small layout problems only after running them on real data (a clipped axis, overlapping row labels).

Although I learnt a lot, The AI often gave conclusion before the evidence existed, and I had to ensure if the plots rendered were correct and if my interepretation of the results was at par with the AI's inference. 

Because I only had access to the free versions for the AI it was a challenge to keep giving the AI context and repeating our finding and goals


