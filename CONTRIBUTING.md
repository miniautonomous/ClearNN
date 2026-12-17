# Contributing

Thanks for taking an interest in this repository. It's the companion code to Chapters 3, 4 and 5 of _"Deep Learning
in the Visual Domain: Backpropagation in Theory, Code & Practice for Convolutional Networks and Vision Transformers"_,
and we (José and François) wrote it so that every line of the book's backpropagation math has a line of code you can
step through, change, and break. Reading it is a good start; poking at it is better.

<br>

## Fork it, break it, extend it
Forking is encouraged, and it's our preferred way for you to make this your own. Add the [CLS] token the ViT is
missing, give the attention layer more heads, vectorize a loop we left explicit on purpose, train on more than three
digits -- whatever you're curious about, go for it. You don't need our permission to experiment in your own fork.

One habit worth picking up: whenever you change a backward pass, run the tests. The finite-difference checks compare
every layer's analytic gradient against a numerical one and name the layer that disagrees, which is exactly how we
found (and fixed) the bugs we made along the way.

<br>

## Reach out
Derived a gradient a different way and want to compare notes? Got the ViT to classify a hundred digits? Found a spot
where the code and the book don't seem to agree? We'd genuinely like to hear about it -- find us at:

**Discord: [https://discord.gg/Drd7QbfzTE](https://discord.gg/Drd7QbfzTE)**
**Email: [miniautonomous@gmail.com](mailto:miniautonomous@gmail.com)**

<br>

## Pull requests
PRs against this repository are accepted, though forking and reaching out (above) is our preferred way for people to
engage with this repo. If you do open one:
* Nothing merges into `main` without a review from José or François. That's not a judgment on your PR -- it's just
  how we keep this repo matching what the book actually describes, so readers following along don't get confused by
  drift between the two. For the same reason, a change that makes the code faster but no longer reads like the
  book's equations may be better suited to your fork.
* If your PR sits open for a while, it's not being ignored -- reviewing takes us time alongside everything else. Feel
  free to ping us on Discord or by email if it's been a while and you haven't heard anything.
* Small, focused PRs are much easier for us to review than large ones. If you're planning something big, it's worth
  reaching out first to talk it through.
* Please run the test suite before opening a PR, and add a finite-difference test if you add or change a layer
  (`tests/test_layernorm.py` is a short example to copy):
  ```
  pip install -e ".[dev]"
  pytest
  ```

<br>

## Known limitations, if you're looking for something to work on
* **No [CLS] token or positional embeddings.** The `EmbeddingLayer` docstring describes both, but the layer
  implements only the embedding matrix. Adding them -- with their gradients, and a test to prove it -- would be a
  great first contribution.
* **Single-head attention.** `AttentionLayer` implements one attention head. Multi-head attention is the natural next
  step.
* **The convolution layer only supports stride = kernel size and no padding.** `ConvLayer` currently accepts a
  padding value, but doesn't use it yet. Hint. Hint.
* **Small training runs.** The networks train full-batch through *SciPy*'s optimizers, which is why the ViT demo uses
  three images. A mini-batch training loop would let the same layers train on far more data.
* **Speed.** The code favors a one-to-one match with the book's equations over speed, so there are plenty of explicit
  loops. Vectorized versions that keep the tests green are welcome -- in your fork, or as a PR if they still read
  like the math.
