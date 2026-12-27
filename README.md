# Computer Vision Recipes

Four self-contained computer-vision projects to learn from. Each folder has its own code and instructions.

### Meme search — [`meme_search/`](meme_search/)
Describe a situation, get back a blank meme template with its text boxes pre-filled (CLIP fine-tuned on text-free memes).

![Meme search](images/meme.png)

### PDF parser — [`pdf_parser/`](pdf_parser/)
Detect page layout with a fine-tuned YOLO, then turn each region into structured markdown/JSON with a small VLM.

![PDF parser](images/pdf.png)

### Tennis tracking — [`tennis/`](tennis/)
Track the ball, players and court lines from broadcast video with a tiny distilled model.

### World model — [`world_model/lightroom/`](world_model/lightroom/)
A playable "dream" of a 2D room: a VQ-VAE tokenizer plus a Genie-style transformer that predicts the next frame from your actions.

Weights: [NeelContractor/lightroom-world-model](https://huggingface.co/NeelContractor/lightroom-world-model) · Run instructions: [`world_model/lightroom/README.md`](world_model/lightroom/README.md)
