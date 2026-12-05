# Bundled inference assets

The project uses the configuration template and tokenizer from Ronen Eldan and Yuanzhi Li's TinyStories project. Both JSON files are preserved byte for byte from revision `52dabea9997faf578489d619249616926e54ed18` of [TinyStories-28M](https://huggingface.co/roneneldan/TinyStories-28M/tree/52dabea9997faf578489d619249616926e54ed18).

- [config.json](assets/model/config.json) contains the upstream GPT-Neo configuration used to initialize our model. [Upstream file](https://huggingface.co/roneneldan/TinyStories-28M/blob/52dabea9997faf578489d619249616926e54ed18/config.json)
- [tokenizer.json](assets/model/tokenizer.json) is the GPT-2 byte-level BPE tokenizer named in the [TinyStories usage example](https://huggingface.co/roneneldan/TinyStories-28M/blob/52dabea9997faf578489d619249616926e54ed18/readme.md). Its SHA-256 matches the [EleutherAI GPT-Neo-125M tokenizer](https://huggingface.co/EleutherAI/gpt-neo-125m/blob/21def0189f5705e2521767faed922f1f15e7d7db/tokenizer.json) exactly. [TinyStories copy](https://huggingface.co/roneneldan/TinyStories-28M/blob/52dabea9997faf578489d619249616926e54ed18/tokenizer.json)

## GPT-2

[Upstream license](https://raw.githubusercontent.com/openai/gpt-2/9b63575ef42771a015060c964af2c3da4cf7c8ab/LICENSE)

Modified MIT License

Software Copyright (c) 2019 OpenAI

We don’t claim ownership of the content you create with GPT-2, so it is yours to do with as you please.
We only ask that you use GPT-2 responsibly and clearly indicate your content was created using GPT-2.

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
associated documentation files (the "Software"), to deal in the Software without restriction,
including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

The above copyright notice and this permission notice shall be included
in all copies or substantial portions of the Software.
The above copyright notice and this permission notice need not be included
with content created by the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS
BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE
OR OTHER DEALINGS IN THE SOFTWARE.

## GPT-Neo

[Upstream license](https://raw.githubusercontent.com/EleutherAI/gpt-neo/master/LICENSE)

MIT License

Copyright (c) 2020 EleutherAI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
