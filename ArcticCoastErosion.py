# -*- coding: utf-8 -*-
"""
Created on Mon Jul 28 17:54:33 2025

@author: Nazmul Huda Jewel
Arctic Coastal Erosion prediction phase 1 (only synthetic data and hyphothetical scenaio
"""

import pandas as pd
import geopandas as gpd
import plotly.graph_objects as go
import plotly.io as pio
import os
import logging
import numpy as np
from pykrige.ok import OrdinaryKriging
from sklearn.ensemble import RandomForestRegressor
from sklearn.cluster import KMeans
import requests
import sqlite3
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from scipy.stats import pearsonr
import dash
from dash import dcc, html
from dash.dependencies import Input, Output

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Load and process data
def load_data(csv_path, geojson_path=None, api_url=None):
    """
    Load and preprocess CSV, GeoJSON, and API data.
    Args:
        csv_path (str): Path to CSV file.
        geojson_path (str): Path to GeoJSON file (optional).
        api_url (str): API URL for real-time data (optional).
    Returns:
        tuple: (df, agg_data, gdf) or (None, None, None) if error.
    """
    try:
        # Verify CSV path
        logging.info(f"Checking CSV path: {csv_path}")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CSV file not found at: {csv_path}")
        if not os.path.isfile(csv_path):
            raise ValueError(f"Path is not a file: {csv_path}")
        if os.path.getsize(csv_path) == 0:
            raise ValueError(f"CSV file is empty: {csv_path}")
        
        # Read CSV
        df = pd.read_csv(csv_path, encoding='utf-8')
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"Expected DataFrame, got {type(df)}")
        
        # Verify columns
        required_columns = ['site_id', 'latitude', 'longitude', 'erosion_rate', 'carbon_flux', 
                           'co2_flux', 'risk_category', 'infrastructure_risk_score', 'year']
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        
        logging.info(f"CSV loaded. Shape: {df.shape}, Columns: {df.columns.tolist()}")
        logging.info(f"First few rows:\n{df.head().to_string()}")
        
        # Clean data
        df['erosion_rate'] = pd.to_numeric(df['erosion_rate'], errors='coerce').fillna(0)
        df['carbon_flux'] = pd.to_numeric(df['carbon_flux'], errors='coerce').fillna(0)
        df['co2_flux'] = pd.to_numeric(df['co2_flux'], errors='coerce').fillna(0)
        df['infrastructure_risk_score'] = pd.to_numeric(df['infrastructure_risk_score'], errors='coerce').fillna(0)
        df['latitude'] = pd.to_numeric(df['latitude'], errors='coerce').fillna(0)
        df['longitude'] = pd.to_numeric(df['longitude'], errors='coerce').fillna(0)
        df['year'] = df['year'].astype(str)
        
        # Aggregate data
        agg_data = df.groupby('site_id').agg({
            'latitude': 'first',
            'longitude': 'first',
            'erosion_rate': 'mean',
            'carbon_flux': 'sum',
            'co2_flux': 'sum',
            'risk_category': 'last',
            'infrastructure_risk_score': 'mean'
        }).reset_index()
        agg_data.columns = ['site_id', 'latitude', 'longitude', 'avg_erosion_rate', 
                           'total_carbon_flux', 'total_co2_flux', 'risk_category', 
                           'infrastructure_risk_score']
        
        # Load GeoJSON (optional)
        gdf = None
        if geojson_path and os.path.exists(geojson_path):
            gdf = gpd.read_file(geojson_path)
            gdf = gdf.to_crs("EPSG:3338")
            logging.info(f"GeoJSON loaded. Shape: {gdf.shape}")
        
        # Load API data (placeholder)
        if api_url:
            response = requests.get(api_url)
            if response.status_code == 200:
                api_data = pd.DataFrame(response.json())
                logging.info(f"API data loaded. Shape: {api_data.shape}")
            else:
                logging.warning(f"API request failed: {response.status_code}")
        
        # Store in SQLite
        conn = sqlite3.connect('erosion_data.db')
        df.to_sql('raw_data', conn, if_exists='replace', index=False)
        agg_data.to_sql('agg_data', conn, if_exists='replace', index=False)
        conn.close()
        
        return df, agg_data, gdf
    except FileNotFoundError as e:
        logging.error(f"File error: {e}")
        return None, None, None
    except pd.errors.ParserError as e:
        logging.error(f"CSV parsing error: {e}")
        return None, None, None
    except TypeError as e:
        logging.error(f"Type error: {e}")
        return None, None, None
    except ValueError as e:
        logging.error(f"Value error: {e}")
        return None, None, None
    except Exception as e:
        logging.error(f"Unexpected error: {e}")
        return None, None, None

# Geospatial analysis
def perform_geospatial_analysis(df, agg_data, gdf=None):
    """
    Perform kriging, clustering, and spatial joins.
    Args:
        df (DataFrame): Raw data.
        agg_data (DataFrame): Aggregated data.
        gdf (GeoDataFrame): Optional GeoJSON data.
    Returns:
        tuple: (kriged_data, clusters, joined_data).
    """
    try:
        # Kriging
        ok = OrdinaryKriging(
            agg_data['longitude'], agg_data['latitude'], agg_data['avg_erosion_rate'],
            variogram_model='spherical', verbose=False, enable_plotting=False
        )
        gridx = np.linspace(agg_data['longitude'].min(), agg_data['longitude'].max(), 100)
        gridy = np.linspace(agg_data['latitude'].min(), agg_data['latitude'].max(), 100)
        z, _ = ok.execute('grid', gridx, gridy)
        kriged_data = pd.DataFrame({
            'longitude': gridx.repeat(100),
            'latitude': np.tile(gridy, 100),
            'kriged_erosion_rate': z.flatten()
        })
        
        # Clustering
        X = agg_data[['avg_erosion_rate', 'total_carbon_flux', 'infrastructure_risk_score']].fillna(0)
        kmeans = KMeans(n_clusters=4, random_state=42).fit(X)
        agg_data['cluster'] = kmeans.labels_
        
        # Spatial join
        joined_data = agg_data
        if gdf is not None:
            gdf_points = gpd.GeoDataFrame(
                agg_data, geometry=gpd.points_from_xy(agg_data.longitude, agg_data.latitude), crs="EPSG:4326"
            ).to_crs("EPSG:3338")
            joined_data = gpd.sjoin(gdf_points, gdf, how='left', predicate='intersects')
        
        return kriged_data, agg_data, joined_data
    except Exception as e:
        logging.error(f"Geospatial analysis error: {e}")
        return None, None, None

# Machine learning prediction
def train_erosion_model(df):
    """
    Train Random Forest to predict erosion_rate.
    Args:
        df (DataFrame): Raw data.
    Returns:
        tuple: (model, feature_importance).
    """
    try:
        features = ['carbon_flux', 'co2_flux', 'infrastructure_risk_score']  # Simplified for CSV
        X = df[features].fillna(0)
        y = df['erosion_rate'].fillna(0)
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X, y)
        
        feature_importance = pd.DataFrame({
            'feature': features,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return model, feature_importance
    except Exception as e:
        logging.error(f"ML training error: {e}")
        return None, None

# Climate impact analysis
def analyze_climate_impact(agg_data):
    """
    Estimate CO2 emissions and correlations.
    Args:
        agg_data (DataFrame): Aggregated data.
    Returns:
        dict: Emissions and correlation results.
    """
    try:
        total_co2 = agg_data['total_co2_flux'].sum()
        corr, p_value = pearsonr(agg_data['avg_erosion_rate'].fillna(0), agg_data['total_carbon_flux'].fillna(0))
        return {
            'total_co2_emissions': total_co2,
            'erosion_carbon_correlation': corr,
            'correlation_p_value': p_value
        }
    except Exception as e:
        logging.error(f"Climate analysis error: {e}")
        return {}

# Create interactive heatmap
def create_heatmap(df, agg_data, kriged_data, year_filter='All', output_file='erosion_heatmap.html'):
    """
    Generate Plotly heatmap with kriged data and clusters.
    Args:
        df (DataFrame): Raw data.
        agg_data (DataFrame): Aggregated data.
        kriged_data (DataFrame): Kriged data.
        year_filter (str): Year filter.
        output_file (str): Output file path.
    """
    try:
        plot_data = agg_data if year_filter == 'All' else df[df['year'] == year_filter][[
            'site_id', 'latitude', 'longitude', 'erosion_rate', 'carbon_flux', 'co2_flux', 
            'risk_category', 'infrastructure_risk_score', 'cluster'
        ]].rename(columns={
            'erosion_rate': 'avg_erosion_rate',
            'carbon_flux': 'total_carbon_flux',
            'co2_flux': 'total_co2_flux'
        })
        
        if plot_data.empty:
            raise ValueError(f"No data for year: {year_filter}")
        
        risk_markers = {'Low': 'circle', 'Moderate': 'triangle-up', 'High': 'diamond', 'Extreme': 'square'}
        traces = [
            go.Scattergeo(
                lon=kriged_data['longitude'],
                lat=kriged_data['latitude'],
                mode='markers',
                marker=dict(size=5, color=kriged_data['kriged_erosion_rate'], colorscale='RdBu', 
                           reversescale=True, cmin=0, cmax=10, showscale=False),
                opacity=0.3,
                hoverinfo='none'
            ),
            go.Scattergeo(
                lon=plot_data['longitude'],
                lat=plot_data['latitude'],
                mode='markers',
                marker=dict(
                    size=plot_data['total_carbon_flux'].apply(lambda x: min(x / 10, 20)),
                    color=plot_data['avg_erosion_rate'],
                    colorscale='RdBu',
                    reversescale=True,
                    cmin=0,
                    cmax=10,
                    colorbar=dict(title='Erosion Rate (m/year)'),
                    symbol=plot_data['risk_category'].map(risk_markers),
                    line=dict(width=1, color='black')
                ),
                text=plot_data.apply(
                    lambda row: (
                        f"Site: {row['site_id']}<br>"
                        f"Erosion Rate: {row['avg_erosion_rate']:.2f} m/year<br>"
                        f"Carbon Flux: {row['total_carbon_flux']:.2f} kg/m²<br>"
                        f"CO2 Flux: {row['total_co2_flux']:.2f} kg/m²<br>"
                        f"Risk Category: {row['risk_category']}<br>"
                        f"Cluster: {row['cluster']}<br>"
                        f"Infrastructure Risk: {row['infrastructure_risk_score']:.2f}"
                    ), axis=1
                ),
                hoverinfo='text'
            )
        ]
        
        layout = go.Layout(
            title=dict(text='Beaufort Sea Coastal Erosion Heatmap', font=dict(size=24), x=0.5, xanchor='center'),
            geo=dict(
                scope='world',
                projection=dict(type='mercator'),
                showland=True,
                landcolor='rgb(243, 243, 243)',
                showocean=True,
                oceancolor='rgb(204, 229, 255)',
                lonaxis=dict(range=[-145, -135]),
                lataxis=dict(range=[68.5, 71.5])
            ),
            margin=dict(t=80, b=50, l=50, r=50),
            height=600
        )
        
        fig = go.Figure(data=traces, layout=layout)
        fig.add_annotation(text=f"Year: {year_filter}", xref="paper", yref="paper", x=0.02, y=0.98, 
                          showarrow=False, font=dict(size=14))
        
        pio.write_html(fig, file=output_file, auto_open=True)
        pio.write_png(fig, file=output_file.replace('.html', '.png'), width=1200, height=600)
        logging.info(f"Heatmap saved to {output_file}")
    except Exception as e:
        logging.error(f"Heatmap creation error: {e}")

# Generate stakeholder report
def generate_report(agg_data, climate_results, output_file='erosion_report.pdf'):
    """
    Generate PDF report for high-risk sites and climate impact.
    Args:
        agg_data (DataFrame): Aggregated data.
        climate_results (dict): Climate analysis results.
        output_file (str): Output PDF path.
    """
    try:
        c = canvas.Canvas(output_file, pagesize=letter)
        c.setFont("Helvetica", 12)
        c.drawString(100, 750, "Arctic Coastal Erosion Analysis Report")
        c.drawString(100, 730, f"Total CO2 Emissions: {climate_results.get('total_co2_emissions', 0):.2f} kg/m²")
        c.drawString(100, 710, f"Erosion-Carbon Correlation: {climate_results.get('erosion_carbon_correlation', 0):.2f} "
                              f"(p-value: {climate_results.get('correlation_p_value', 0):.4f})")
        c.drawString(100, 690, "High-Risk Sites (Top 10 by Erosion Rate)")
        
        high_risk = agg_data[agg_data['risk_category'].isin(['High', 'Extreme'])][
            ['site_id', 'avg_erosion_rate', 'total_co2_flux', 'infrastructure_risk_score']
        ].nlargest(10, 'avg_erosion_rate')
        
        y = 670
        for _, row in high_risk.iterrows():
            text = (f"Site {row['site_id']}: Erosion = {row['avg_erosion_rate']:.2f} m/year, "
                    f"CO2 Flux = {row['total_co2_flux']:.2f} kg/m², Risk Score = {row['infrastructure_risk_score']:.2f}")
            c.drawString(100, y, text)
            y -= 20
        
        c.save()
        logging.info(f"Report saved to {output_file}")
    except Exception as e:
        logging.error(f"Report generation error: {e}")

# Dash dashboard
app = dash.Dash(__name__)

app.layout = html.Div([
    html.H1("Arctic Coastal Erosion Dashboard"),
    dcc.Dropdown(
        id='year-filter',
        options=[
            {'label': 'All Years', 'value': 'All'},
            {'label': '2019', 'value': '2019'},
            {'label': '2020', 'value': '2020'}
        ],
        value='All',
        style={'width': '50%'}
    ),
    dcc.Graph(id='heatmap')
])

@app.callback(
    Output('heatmap', 'figure'),
    [Input('year-filter', 'value')]
)
def update_heatmap(year_filter):
    """
    Update heatmap based on year filter.
    Args:
        year_filter (str): Selected year.
    Returns:
        dict: Plotly figure.
    """
    df, agg_data, _ = load_data(csv_path)
    if df is None or agg_data is None:
        return go.Figure()
    
    kriged_data, agg_data, _ = perform_geospatial_analysis(df, agg_data)
    if kriged_data is None:
        return go.Figure()
    
    plot_data = agg_data if year_filter == 'All' else df[df['year'] == year_filter][[
        'site_id', 'latitude', 'longitude', 'erosion_rate', 'carbon_flux', 'co2_flux', 
        'risk_category', 'infrastructure_risk_score', 'cluster'
    ]].rename(columns={
        'erosion_rate': 'avg_erosion_rate',
        'carbon_flux': 'total_carbon_flux',
        'co2_flux': 'total_co2_flux'
    })
    
    risk_markers = {'Low': 'circle', 'Moderate': 'triangle-up', 'High': 'diamond', 'Extreme': 'square'}
    traces = [
        go.Scattergeo(
            lon=kriged_data['longitude'],
            lat=kriged_data['latitude'],
            mode='markers',
            marker=dict(size=5, color=kriged_data['kriged_erosion_rate'], colorscale='RdBu', 
                       reversescale=True, cmin=0, cmax=10, showscale=False),
            opacity=0.3,
            hoverinfo='none'
        ),
        go.Scattergeo(
            lon=plot_data['longitude'],
            lat=plot_data['latitude'],
            mode='markers',
            marker=dict(
                size=plot_data['total_carbon_flux'].apply(lambda x: min(x / 10, 20)),
                color=plot_data['avg_erosion_rate'],
                colorscale='RdBu',
                reversescale=True,
                cmin=0,
                cmax=10,
                colorbar=dict(title='Erosion Rate (m/year)'),
                symbol=plot_data['risk_category'].map(risk_markers),
                line=dict(width=1, color='black')
            ),
            text=plot_data.apply(
                lambda row: (
                    f"Site: {row['site_id']}<br>"
                    f"Erosion Rate: {row['avg_erosion_rate']:.2f} m/year<br>"
                    f"Carbon Flux: {row['total_carbon_flux']:.2f} kg/m²<br>"
                    f"CO2 Flux: {row['total_co2_flux']:.2f} kg/m²<br>"
                    f"Risk Category: {row['risk_category']}<br>"
                    f"Cluster: {row['cluster']}"
                ), axis=1
            ),
            hoverinfo='text'
        )
    ]
    
    layout = go.Layout(
        title='Beaufort Sea Coastal Erosion Heatmap',
        geo=dict(
            scope='world',
            projection=dict(type='mercator'),
            showland=True,
            landcolor='rgb(243, 243, 243)',
            showocean=True,
            oceancolor='rgb(204, 229, 255)',
            lonaxis=dict(range=[-145, -135]),
            lataxis=dict(range=[68.5, 71.5])
        ),
        height=600
    )
    
    return go.Figure(data=traces, layout=layout)

# Main function
def main():
    """
    Main function to run the Arctic Coastal Erosion Analysis System.
    """
    global csv_path
    csv_path = "C:/Users/nazmu/OneDrive/Documents/Arctic/erosion_data_20250728_144611.csv"
    geojson_path = None  # Update with actual path, e.g., community_boundaries.geojson
    api_url = None  # Placeholder: e.g., 'https://api.noaa.gov/arctic-erma'
    
    logging.info(f"Working directory: {os.getcwd()}")
    logging.info(f"CSV path exists: {os.path.exists(csv_path)}")
    
    df, agg_data, gdf = load_data(csv_path, geojson_path, api_url)
    if df is None or agg_data is None:
        logging.error("Failed to load data. Exiting.")
        return
    
    kriged_data, agg_data, joined_data = perform_geospatial_analysis(df, agg_data, gdf)
    if kriged_data is None:
        logging.error("Geospatial analysis failed. Exiting.")
        return
    
    model, feature_importance = train_erosion_model(df)
    if model is not None:
        logging.info(f"Feature importance:\n{feature_importance.to_string()}")
    
    climate_results = analyze_climate_impact(agg_data)
    logging.info(f"Climate impact: {climate_results}")
    
    for year in ['All', '2019', '2020']:
        output_file = os.path.join(os.getcwd(), f'erosion_heatmap_{year}.html')
        create_heatmap(df, agg_data, kriged_data, year_filter=year, output_file=output_file)
    
    generate_report(agg_data, climate_results)
    agg_data.to_csv(os.path.join(os.getcwd(), 'processed_erosion_data.csv'), index=False)
    logging.info("Processed data exported to processed_erosion_data.csv")
    
    # Run Dash app
    app.run_server(debug=True)

if __name__ == '__main__':
    main()
