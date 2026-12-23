#!/usr/bin/env python3
"""
This script is an example of how to use the v3 turn-taking (VAP) models with two WAV files.

model_type="normal-ver3" selects the v3 models; size picks one of them:
  "small"   (CPC encoder)
  "medium"  (Mimi encoder)
  "medium+" (Mimi + Nemotron encoders)
  "large"   (the teacher model on a speech LLM; needs a GPU, device="cuda")
v3 models run at 12.5 Hz with a 30 s context (frame_rate and context_len_sec are not used).
"""

import sys
import os

# For debugging purposes, you can uncomment the following line to add the src directory to the path.
# This allows you to import modules from the src directory without pip installing the package.
# Uncomment the line below if you need to run this script directly without installing the package.

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../src/')))

from maai import Maai, MaaiInput, MaaiOutput

def test():

    wav1 = MaaiInput.Wav(wav_file_path="../wav_sample/jpn_inoue_16k.wav")
    wav2 = MaaiInput.Wav(wav_file_path="../wav_sample/jpn_sumida_16k.wav")

    output = MaaiOutput.ConsoleBar()

    maai = Maai(
        mode="vap",
        lang="jp",
        model_type="normal-ver3",
        size="medium",
        audio_ch1=wav1,
        audio_ch2=wav2,
        device="cpu",
    )

    maai.start()

    while True:
        result = maai.get_result()
        output.update(result)
        
if __name__ == "__main__":
    test()
