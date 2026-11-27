from setuptools import setup, find_packages
setup(name="eddc-framework", version="1.2.1+paper", packages=find_packages(),
      description="EDDC v1.2.1 paper code", python_requires=">=3.9",
      install_requires=["PyYAML>=6.0", "numpy>=1.21"],
      extras_require={"api":["openai>=1.0"]}, license="Apache-2.0")
