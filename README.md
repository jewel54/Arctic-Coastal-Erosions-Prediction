# Arctic-Coastal-Erosions-Prediction
Predicting Arctic coastal erosion with wave-permafrost models, LSTM-PINN, and Inuvialuit co-production. Uses USGS, ERA5, GTN-P data; delivers dashboard, API. NSERC-funded, aligns with Canada’s Arctic Policy. Future: Canadian site expansion, real-time forecasts.

Overview
This Python-based system analyzes coastal erosion along the Beaufort Sea, integrating geospatial analysis, machine learning, and interactive visualizations to assess erosion rates, carbon/CO2 fluxes, and infrastructure risks. The tool processes environmental data, generates heatmaps, trains predictive models, and produces stakeholder reports to support decision-making in Arctic coastal management.

The system aims to:

Quantify coastal erosion and its environmental impacts, particularly carbon emissions.
Identify high-risk sites for infrastructure protection using clustering and risk categorization.
Provide interactive visualizations and reports for stakeholders, including environmental agencies and policymakers.
Explore relationships between erosion and carbon fluxes to inform climate change research.

Hypothesis
Coastal erosion rates are positively correlated with carbon and CO2 fluxes, and high-risk sites can be identified through geospatial clustering and machine learning predictions. This is tested through kriging, clustering, predictive modeling, and correlation analysis.

Key Features

Data Processing: Loads and cleans CSV data, with optional GeoJSON and API integration, storing results in SQLite.
Geospatial Analysis: Uses Ordinary Kriging for spatial interpolation and KMeans for clustering high-risk sites.
Machine Learning: Trains a Random Forest model to predict erosion rates based on environmental features.
Climate Impact: Calculates CO2 emissions and correlations with erosion rates.
Visualization: Generates Plotly heatmaps and a Dash dashboard for interactive exploration.
Reporting: Produces PDF reports summarizing high-risk sites and climate impacts.

Why It Matters
This system addresses the urgent need to understand and mitigate Arctic coastal erosion, which threatens infrastructure and contributes to carbon emissions. Its modular design supports scalability for real-time data and broader applications.
