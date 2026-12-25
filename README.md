<!-- SECOURSES:START -->
<div align="center">

# SUPIR AI Image Upscaler App: Restore and Enhance Photos Locally

**SECourses SUPIR app with batch folders, face restoration, LoRA support and side by side comparison, installed with one click on Windows, Linux and cloud GPUs.**

<a href="https://www.patreon.com/posts/99176057"><img src="https://img.shields.io/badge/Patreon-Get%20the%20files-F96854?style=for-the-badge&amp;logo=patreon&amp;logoColor=white" alt="SUPIR 1-Click Installer for Windows, Linux, Cloud &amp; Free Kaggle"></a>
<a href="https://furkangozukara.com/apps/supir-1-click-installer-for-windows-linux-cloud-free-kaggle/"><img src="https://img.shields.io/badge/Guide-furkangozukara.com-0EA5E9?style=for-the-badge&amp;logo=readthedocs&amp;logoColor=white" alt="Guide on furkangozukara.com"></a>
<a href="https://www.youtube.com/watch?v=OYxVEvDf284"><img src="https://img.shields.io/badge/YouTube-SECourses-C50C0C?style=for-the-badge&amp;logo=youtube&amp;logoColor=white" alt="SECourses video tutorial on YouTube"></a>
<a href="https://discord.com/servers/software-engineering-courses-secourses-772774097734074388"><img src="https://img.shields.io/badge/Discord-Community-5865F2?style=for-the-badge&amp;logo=discord&amp;logoColor=white" alt="SECourses Discord community"></a>

</div>

> [!IMPORTANT]
> **This copy is made for SECourses Patreon members.** Get the 1-click installer, the files and every update from this Patreon post: **[SUPIR 1-Click Installer for Windows, Linux, Cloud & Free Kaggle](https://www.patreon.com/posts/99176057)**
>
> Not a member, or have a question about the SECourses files? Ask me through [the About page of furkangozukara.com](https://furkangozukara.com/about/).
>
> Original project: [Fanghua-Yu/SUPIR](https://github.com/Fanghua-Yu/SUPIR)

SUPIR is a diffusion model that restores and upscales photos. It is built on SDXL and rebuilds detail in small, blurry and damaged pictures. This repository holds the SECourses app around it, first released in February 2024 and at version 101 since November 2025.

The installers on Patreon download this repository, the models and the matching libraries, then open the app in your browser. The same post has installers for RunPod, Massed Compute and Linux, plus a notebook for a free Kaggle account.

## What you get

- Single image and whole folder upscaling, with an option to skip pictures that are already done
- Face restoration, including a mode that rebuilds only the face and leaves the rest untouched
- Up to 4 SDXL LoRAs at once, each with its own strength, and your own SDXL checkpoints
- Limits for maximum megapixels and maximum resolution, with a correct size preview before you start
- Compare tab with a slider for your last 20 results or any two pictures
- Presets you can save and load, with settings stored inside each saved image
- Optional automatic captions with LLaVA
- Libraries built for RTX 1000 to RTX 5000 cards and A100, H100 and B200 cloud GPUs

## 📺 Video tutorials

<table>
<tr>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=OYxVEvDf284"><img src="https://img.youtube.com/vi/OYxVEvDf284/maxresdefault.jpg" width="100%" alt="Enhance Images Like in Sci-Fi Movies on an 8 GB GPU: SUPIR AI Upscaler Full Tutorial (2024)"></a><br><a href="https://www.youtube.com/watch?v=OYxVEvDf284"><b>Enhance Images Like in Sci-Fi Movies on an 8 GB GPU: SUPIR AI Upscaler Full Tutorial (2024)</b></a><br><a href="https://furkangozukara.com/videos/enhance-images-like-in-sci-fi-movies-on-an-8-gb-gpu-supir-ai-upscaler/">Chapters, notes and transcript</a></td>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=PqREA6-bC3w"><img src="https://img.youtube.com/vi/PqREA6-bC3w/maxresdefault.jpg" width="100%" alt="Restore and Upscale Old, Blurry Photos With AI: SUPIR Full Tutorial With 10 Real Tests (2024)"></a><br><a href="https://www.youtube.com/watch?v=PqREA6-bC3w"><b>Restore and Upscale Old, Blurry Photos With AI: SUPIR Full Tutorial With 10 Real Tests (2024)</b></a><br><a href="https://furkangozukara.com/videos/restore-and-upscale-old-blurry-photos-with-ai-supir-full-tutorial/">Chapters, notes and transcript</a></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=RjMJh9fAO10"><img src="https://img.youtube.com/vi/RjMJh9fAO10/maxresdefault.jpg" width="100%" alt="How To Install &amp; Use SUPIR : SOTA Image Upscaler On RunPod - 1 Click Easy Install &amp; Run"></a><br><a href="https://www.youtube.com/watch?v=RjMJh9fAO10"><b>How To Install &amp; Use SUPIR : SOTA Image Upscaler On RunPod - 1 Click Easy Install &amp; Run</b></a><br><a href="https://furkangozukara.com/videos/how-to-install-use-supir-sota-image-upscaler-on-runpod-1-click-easy/">Chapters, notes and transcript</a></td>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=F_wf1uHqZRA"><img src="https://img.youtube.com/vi/F_wf1uHqZRA/maxresdefault.jpg" width="100%" alt="SUPIR Is The Very Best Ultimate Upscaler Better Than Magnific &amp; Topaz AI - Updated Gradio APP"></a><br><a href="https://www.youtube.com/watch?v=F_wf1uHqZRA"><b>SUPIR Is The Very Best Ultimate Upscaler Better Than Magnific &amp; Topaz AI - Updated Gradio APP</b></a><br><a href="https://furkangozukara.com/videos/supir-is-the-very-best-ultimate-upscaler-better-than-magnific-topaz/">Chapters, notes and transcript</a></td>
</tr>
</table>

## 🖼️ The app

![SECourses SUPIR image upscaler app interface](https://github.com/user-attachments/assets/19237667-e5ba-42d6-9716-dfa0061a65c0)

## 🚀 How to install

1. Install Python 3.10.11 and Git. The [PC setup guide](https://furkangozukara.com/guides/ai-requirements-installer-windows-ubuntu/) covers every tool that AI apps need.
2. Download the latest zip from the [SUPIR post on Patreon](https://www.patreon.com/posts/99176057) and extract it to a short folder path.
3. Run `Windows_Install_or_Update.bat`. It installs the app and downloads the models, continues after a broken download and checks every file.
4. Start the app with `Windows_Start_SUPIR_app.bat`.

You can skip the large LLaVA model with `Windows_Model_Download_Min.bat`. LLaVA only writes captions, and a short prompt typed by you works too.

## 🎛️ Settings that change the result most

| Setting | What it does |
| --- | --- |
| Text Guidance Scale | Lower stays close to the original, higher adds more new detail |
| Sampler | EDM is more loyal to the input, DPM++ 2M can add more detail |
| Max Megapixels | Stops the upscale at the size you choose, even with a large factor |
| First Downscale to Match Target Upscale Size | Shrinks the input first, then upscales it, to sharpen a large but soft photo |
| Only Face Restoration | Applies SUPIR to the face and a plain Lanczos resize to the rest |

## 📁 What the files do

| File or folder | Purpose |
| --- | --- |
| `gradio_demo.py` | The app: Upscale, Restored Faces, Outputs, Compare Images and Download Checkpoints tabs |
| `SUPIR/`, `sgm/`, `options/` | The model code and its settings |
| `llava/` | Automatic captions |
| `presets/`, `styles/` | Default and Replicate presets, and prompt styles |
| `download_models.py` | Model download |
| `ckpt_kaggle.py`, `download_model_kaggle.py`, `requirements_kaggle.txt` | Kaggle version |

The SUPIR model and research are the work of the [original SUPIR project](https://github.com/Fanghua-Yu/SUPIR). SECourses made the app, the installers and the presets.

## 📖 Guides on furkangozukara.com

- [SUPIR 1-Click Installer for Windows, Linux, Cloud & Free Kaggle](https://furkangozukara.com/apps/supir-1-click-installer-for-windows-linux-cloud-free-kaggle/): SUPIR upscales and restores images better than Magnific, for example a 3x upscale from 1024 to 3072 px with face restore, and now supports up to 4 LoRAs.
- [Best Local AI Image Upscaler: SeedVR2, SUPIR, Upscayl Tested](https://furkangozukara.com/guides/best-ai-image-upscaler-local/): Two photos and two screenshots on one RTX 5090: SeedVR2 kept photos closest, UltraSharpV2 every letter, Upscayl is the easy app. Free steps, times, VRAM.
- [AI Video & Image Upscaling Tutorials: SeedVR2, FlashVSR+, RelayVSR, SUPIR](https://furkangozukara.com/playlists/video-and-image-upscalers/): Upscale blurry, low-resolution videos and photos to sharp 4K with local AI upscalers on your own GPU.
- [AI Video Upscaling & Enhancement 2027: Videos & Photos to 4K](https://furkangozukara.com/courses/ai-video-upscaling-and-enhancement-2027-videos-and-photos-to-4k/): AI video enhancer for video editing & videography: enhance video quality, super resolution, 60 fps, DLSS.
- [Image and Video Upscaling and Restoration](https://furkangozukara.com/topics/upscaling/): SECourses Upscaler Pro (SeedVR2, FlashVSR+), SUPIR, AuraSR, CodeFormer, ResShift and video frame interpolation, with installers, comparisons and tutorials.

## 🧩 Related SECourses apps and posts

- **[SECourses Upscaler Pro: SeedVR2 & FlashVSR+ Video and Image Upscaler](https://www.patreon.com/posts/150202809)**: SECourses Upscaler Pro turns low-resolution videos and images into sharp 1080p, 2K and 4K results with nine AI engines in one standalone app. ([guide](https://furkangozukara.com/apps/secourses-upscaler-pro-seedvr2-flashvsr-video-and-image-upscaler/))
- **[SUPIR Image Upscaler Update: RTX 1000 to RTX 5000 & Cloud GPU Support](https://www.patreon.com/posts/138302965)**: SUPIR is still the unchallenged image upscaler; the V91 update brings Torch 2.8, CUDA 12.9, a resumable hash-checked model downloader and faster installs. ([guide](https://furkangozukara.com/apps/supir-image-upscaler-update-rtx-1000-to-rtx-5000-cloud-gpu-support/))
- **[CodeFormer Face Restoration: 1-Click Installers for Windows & Cloud](https://www.patreon.com/posts/104691847)**: CodeFormer robust face restoration and enhancement network as a Gradio app with batch folder processing that never overwrites existing images. ([guide](https://furkangozukara.com/apps/codeformer-face-restoration-1-click-installers-for-windows-cloud/))
- **[AuraSR GigaGAN 4x Upscaler App With Seams Fix & Batch Processing](https://www.patreon.com/posts/121441873)**: AuraSR GigaGAN always upscales images 4x with the same VRAM for any input size; it is fast and VRAM friendly, so it works on weaker PCs. ([guide](https://furkangozukara.com/apps/aurasr-gigagan-4x-upscaler-app-with-seams-fix-batch-processing/))

## ❓ Questions and answers

**Where do I download the SUPIR 1-click installer?**

The latest installer zip is attached to the [SUPIR post on Patreon](https://www.patreon.com/posts/99176057), together with the cloud instructions and the Kaggle notebook.

**How much VRAM does SUPIR need?**

The app runs on 12 GB without LLaVA captions, tested on an RTX 3060. The [full tutorial](https://www.youtube.com/watch?v=OYxVEvDf284) shows the settings for 8 GB cards.

**Is SUPIR better than SeedVR2?**

It depends on the picture. In [our test](https://furkangozukara.com/guides/best-ai-image-upscaler-local/) SeedVR2 7B stayed closest to the real photo and was faster, while SUPIR gave sharp, plausible detail on badly damaged pictures.

**Which preset should I use?**

Use Default to stay close to the original picture. Use Replicate when you want the model to add more detail.

**Can SUPIR upscale videos?**

SUPIR works on single images. For video use [SECourses Upscaler Pro](https://www.patreon.com/posts/150202809), which has SeedVR2, FlashVSR+ and more engines in one app.

## 🔗 SECourses links

[Patreon](https://www.patreon.com/c/SECourses) · [furkangozukara.com](https://furkangozukara.com/) · [YouTube](https://www.youtube.com/@SECourses) · [Discord](https://discord.com/servers/software-engineering-courses-secourses-772774097734074388) · [Stable Diffusion and generative AI hub](https://github.com/FurkanGozukara/Stable-Diffusion) · [About Dr. Furkan Gözükara](https://furkangozukara.com/about/)

<!-- SECOURSES:END -->
