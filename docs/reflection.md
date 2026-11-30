# Individual reflection

> Write this in your own words before submitting.

## What I owned
I set up and ran the projects on my Windows laptop using VS Code. I ran a chi-square analysis in the A/B testing app and ran the social media pipeline. I connected my project folder to GitHub and pushed it. AI (Claude) wrote the code and documentation in this repository, and guided me through setup, errors and GitHub.

## What I learned
The A/B app has a backend (FastAPI) and a front end (React), and both must be running.
In my chi-square test on simulated data, conversion was about 10.4% for control and 11.9% for treatment. The p-value was below 0.05, so the difference was statistically significant.
I used Git to commit files and push them to GitHub. The .gitignore file keeps folders such as .venv and node_modules out of the repository.

## What was hard

The backend setup failed at first because Python 3.13 wasn't installed. The guidance was to install it and create the virtual environment.
Git showed "Repository not found". After I rechecked the repository setup and address, the connection worked.
Git couldn't find my screenshots folder, so I had to check where the files were saved.

## What I would do next

I would first convert collected Reddit and YouTube data into the pipeline's format. Then I would run and test the sentiment model, BERTopic, Neo4j and Elasticsearch. After that, I would build the Kibana dashboards, add Spark NLP and improve the classifier.