# ABE-CLIP:Attribute Binding Enhancement for Compositional Image–Text Matching


## 💡 Highlights

- We propose **Attribute Binding Enhancement (ABE)**, a **training-free** method that exploits local representations of CLIP-like models to improve attribute-object binding in compositional image-text matching. ABE aligns each object with its target attribute, separates it from irrelevant attributes, and then refines the attribute representation using the aligned object.

<div align="center">
  <a href="https://github.com/youpu867-spec/ABE-CLIP/blob/main/Figures/ABE-CLIP_pipeline.pdf">
    <img src="Figures/ABE-CLIP_pipeline.png" alt="Overview of the ABE framework" width="95%">
  </a>
</div>

- We combine **local token-patch alignment** with an **attribute-object binding consistency** term that evaluates whether attributes and objects are supported by mutually consistent visual evidence. These local scores are integrated with global image-text similarity for final matching. Experiments on multiple datasets demonstrate significant improvements in attribute-object binding, including strong gains on fine-grainedly trained models such as **FG-CLIP** and **FineCLIP**.

## 🛠️ Implementation

### 📦 Environment

Create and activate the environment:

```bash
conda create -n abe python=3.10 -y
conda activate abe
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```


## 📊 Results

<div align="center">
  <img src="Figures/res.png" alt="Experimental results of ABE" width="95%">
</div>
