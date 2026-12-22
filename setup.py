import setuptools

setuptools.setup(
    name="textSummarizer",
    version="0.1.0",
    description="Pegasus dialogue summarization, fine-tuned with LoRA on a 4 GB GPU",
    package_dir={"": "src"},
    packages=setuptools.find_packages(where="src"),
)
