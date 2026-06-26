
# Programmed by Mehran Abdollahzadeh


# Hybrid Weather Forecasting Project
# Features:
# • Use of fixed historical data (offline) for forecasting with manual ML models
# • Manual models: linear regression, quadratic polynomial and Ridge (without scikit-learn)
# • color table in the console
# • Draw and save 4 graphs with matplotlib
# • Ability to get real data from OpenWeatherMap API (commented code and ready to activate)

import datetime                    # To work with dates and convert dates
import matplotlib.pyplot as plt    # To draw  graphs
import os                          # To create a folder and work with file paths
import numpy as np                 # Only for matrix operations in polynomial and Ridge models
# import urllib.request            # To get data from API (used in the commented section)
# import json                      # To parse JSON received from API (in the commented section)

# Create a folder to save Graphs
GRAPH_FOLDER = "Forecast_Graphs"       # Fixed folder name to save images
if not os.path.exists(GRAPH_FOLDER):   # If the folder does not exist
    os.makedirs(GRAPH_FOLDER)          # Create it

# Color classes for beautiful and display in the console
class Colors:
    HEADER = '\033[95m'     # Header color
    BLUE = '\033[94m'       # Blue
    CYAN = '\033[96m'       # Cyan
    GREEN = '\033[92m'      # Green
    YELLOW = '\033[93m'     # Yellow
    RED = '\033[91m'        # Red
    BOLD = '\033[1m'        # Bold
    UNDERLINE = '\033[4m'   # Underlined
    END = '\033[0m'         # End of all colors and styles


# Manual machine learning models
def linear_regression_fit(x, y):
    """
    Calculate slope and intercept from origin for simple linear regression (no library)
    Input: x (list of numbers), y (list of numbers of the same length)
    Output: (slope, intercept)
    """
    n = len(x)                                              # Number of data points
    sum_x = sum(x)                                          # Sum of xs
    sum_y = sum(y)                                          # Sum of ys
    sum_xy = sum(xi * yi for xi, yi in zip(x, y))           # Sum of products of x and y
    sum_x2 = sum(xi**2 for xi in x)                         # Sum of squares of x

    denominator = n * sum_x2 - sum_x**2                     # Denominator of slope formula
    if denominator == 0:                                    # Avoid division by zero
        return 0, sum_y / n                                 # If all x are the same

    slope = (n * sum_xy - sum_x * sum_y) / denominator      # Calculate slope
    intercept = (sum_y - slope * sum_x) / n                 # Calculate intercept from origin
    return slope, intercept


def polynomial_regression_fit(x, y, degree=2):
    """
    Fit polynomial regression (arbitrary degree, default 2) using numpy
    Input: x, y lists, degree polynomial degree
    Output: array of coefficients [c0, c1, c2, ...] where c0 is a constant and cn is the coefficient of degree n
    """
    X = np.vander(x, degree + 1, increasing=True)               # Create the Vandermonde matrix
    coeffs = np.linalg.lstsq(X, y, rcond=None)[0]               # Solve the least squares
    return coeffs


def predict_polynomial(coeffs, x_values):
    """
    Prediction using polynomial coefficients
    Input: coeffs (array of coefficients), x_values ​​(list of new x values)
    Output: list of predicted y values
    """
    return [sum(c * (xi ** i) for i, c in enumerate(coeffs)) for xi in x_values]


def ridge_regression_fit(x, y, alpha=0.1):
    """
    Simple Ridge Regression (1st order only) with regularization
    Input: x, y lists, alpha regularization intensity
    Output: array [intercept, slope]
    """
    X = np.vander(x, 2, increasing=True)                        # Matrix [1, x]
    I = np.eye(X.shape[1])                                      # Identity matrix
    coeffs = np.linalg.inv(X.T @ X + alpha * I) @ X.T @ y       # Ridge closure formula
    return coeffs


# Forecasting with different models
def ml_predict(historical_data, days_to_predict=3, model_type='poly'):
    """
    Forecast for the next few days for a parameter (temperature/humidity/wind) with the selected model
    Input:
    historical_data: List of historical values
    days_to_predict: Number of days to predict (default 3)
    model_type: 'linear', 'poly', 'ridge'
    Output: List of predictions (rounded to one decimal place) or None if data is insufficient
    """
    if len(historical_data) < 4:                                                            # Minimum data required for a valid fit
        return None
    
    x = np.arange(len(historical_data))                                                     # Index of past days: 0,1,2,...
    future_x = np.arange(len(historical_data), len(historical_data) + days_to_predict)
    
    if model_type == 'linear':
        slope, intercept = linear_regression_fit(x, historical_data)
        predictions = [slope * fx + intercept for fx in future_x]
        
    elif model_type == 'poly':
        coeffs = polynomial_regression_fit(x, historical_data, degree=2)
        predictions = predict_polynomial(coeffs, future_x)
        
    elif model_type == 'ridge':
        coeffs = ridge_regression_fit(x, historical_data)
        predictions = [coeffs[0] + coeffs[1] * fx for fx in future_x]
        
    else:
        return None
    
    return [round(p, 1) for p in predictions]                                           # Round to one decimal place

# Overall weather forecast by combining models
def predict_weather_ml(historical_temps, historical_humidities,
                      historical_wind_speeds, historical_wind_dirs,
                      days_to_predict=3):
    """
    The main weather forecast function with different models for each parameter
    Output: List of forecast dictionaries for each day or error message
    """
    temp_preds = ml_predict(historical_temps, days_to_predict, 'poly')                   # Temperature → Polynomial
    hum_preds = ml_predict(historical_humidities, days_to_predict, 'linear')             # Humidity → Linear
    wind_preds = ml_predict(historical_wind_speeds, days_to_predict, 'ridge')            # Wind → Ridge

    if not temp_preds:                                                                   # If there was not enough data
        return "Insufficient data."

    avg_wind_dir_deg = sum(historical_wind_dirs) / len(historical_wind_dirs)             # Average wind direction
    wind_dir = get_wind_direction(avg_wind_dir_deg)                                      # Convert degrees to direction name
    
    forecast = []
    current_date = datetime.date.today()
    
    for i in range(days_to_predict):
        date = (current_date + datetime.timedelta(days=i + 1)).strftime('%Y-%m-%d')
        condition = get_weather_condition(hum_preds[i], wind_preds[i], temp_preds[i])
        
        forecast.append({
            'date': date,
            'temp': temp_preds[i],
            'humidity': int(hum_preds[i]),
            'wind_speed': wind_preds[i],
            'wind_dir': wind_dir,
            'condition': condition
        })
    return forecast


def get_wind_direction(deg):
    """Convert wind degrees (0-360) to direction names (North, Northeast, ...)"""
    directions = ['North', 'Northeast', 'East', 'Southeast',
                  'South', 'Southwest', 'West', 'Northwest']
    index = int((deg + 22.5) / 45) % 8
    return directions[index]


def get_weather_condition(humidity, wind_speed, temp):
    """Determine the overall weather situation based on simple rules"""
    if temp < 10:
        return "cold and clear"
    elif humidity > 75:
        return "humid and cloudy"
    elif wind_speed > 7:
        return "strong wind"
    elif humidity < 40:
        return "dry and sunny"
    else:
        return "clear and pleasant"

# Display color table in console
def print_colored_table(forecast):
    """Print forecast table with  colors and beautiful format"""
    print(f"\n{Colors.BOLD}{Colors.CYAN}{'='*120}{Colors.END}")
    print(f"{Colors.BOLD}{Colors.YELLOW} Weather Forecasting with Machine Learning Models "
          f"(Polynomial + Linear + Ridge){Colors.END}")
    print(f"{Colors.BOLD}{Colors.CYAN}{'='*120}{Colors.END}")
    print(f"{Colors.BOLD}| {'Date':<10} | {'Temperature (°C)':<16} | {'Humidity (%)':<12} | "
          f"{'Wind Speed (m/s)':<16} | {'Wind Dir':<10} | {'Overall Status':<22} |{Colors.END}")
    print(f"{Colors.CYAN}-{'-'*118}-{Colors.END}")
    
    for day in forecast:
        temp_color = (Colors.GREEN if day['temp'] > 22 else
                      Colors.YELLOW if day['temp'] > 15 else Colors.BLUE)
        print(f"| {Colors.BOLD}{day['date']:<10}{Colors.END} | "
              f"{temp_color}{day['temp']:>8}{Colors.END}       | "
              f"{Colors.BOLD}{day['humidity']:>8}%{Colors.END}     | "
              f"{Colors.BOLD}{day['wind_speed']:>13}{Colors.END}    | "
              f"{Colors.BOLD}{day['wind_dir']:>8}{Colors.END}    | "
              f"{Colors.CYAN}{day['condition']:>22}{Colors.END} |")
    print(f"{Colors.CYAN}-{'-'*118}-{Colors.END}\n")


# Draw and save 4  graphs
def plot_graphs(historical_temps, historical_humidities,
                historical_wind_speeds, forecast):

    """
    Draw 4  graphs (temperature, humidity, wind, total) and save in a folder
    """
    current_date = datetime.date.today()
    past_days = len(historical_temps)
    past_dates = [current_date - datetime.timedelta(days=past_days - i - 1)
                  for i in range(past_days)]
    future_dates = [current_date + datetime.timedelta(days=i + 1) for i in range(3)]
    all_dates = past_dates + future_dates
    
    forecast_temps = [d['temp'] for d in forecast]
    forecast_hum = [d['humidity'] for d in forecast]
    forecast_wind = [d['wind_speed'] for d in forecast]
    
    plt.style.use('seaborn-v0_8-darkgrid')
    plt.rcParams['figure.figsize'] = (14, 8)
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.titleweight'] = 'bold'
    plt.rcParams['axes.labelweight'] = 'bold'
    
    
    # Temperature graph (polynomial)
    plt.figure()
    plt.plot(past_dates, historical_temps, 'o-', label='Historical data',
             color='#3498db', markersize=8, linewidth=2)
    plt.plot(future_dates, forecast_temps, 's--', label='Forecast (Polynomial)',
             color='#e74c3c', markersize=10, linewidth=3)
    plt.fill_between(future_dates, [t-1.5 for t in forecast_temps],
                     [t+1.5 for t in forecast_temps], alpha=0.2, color='#e74c3c')
    plt.title('Temperature Forecasting with Polynomial Regression Model',
              fontsize=18, pad=20)
    plt.xlabel('Date')
    plt.ylabel('Temperature (°C)')
    plt.legend(frameon=True, fancybox=True, shadow=True)
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPH_FOLDER, "temperature_graph.png"),
                dpi=300, bbox_inches='tight')
    plt.close()
    
    
    # Humidity graph
    plt.figure()
    plt.plot(past_dates, historical_humidities, 'o-', label='Historical',
             color='#2ecc71', markersize=8, linewidth=2)
    plt.plot(future_dates, forecast_hum, 's--', label='Forecast (Linear)',
             color='#f39c12', linewidth=3)
    plt.title('Humidity Forecast with Linear Regression', fontsize=18)
    plt.xlabel('Date')
    plt.ylabel('Humidity (%)')
    plt.legend(frameon=True, fancybox=True, shadow=True)
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPH_FOLDER, "humidity_graph.png"),
                dpi=300, bbox_inches='tight')
    plt.close()
    
    
    
    # wind graph
    plt.figure()
    plt.plot(past_dates, historical_wind_speeds, 'o-', label='Historical',
             color='#9b59b6', markersize=8, linewidth=2)
    plt.plot(future_dates, forecast_wind, 's--', label='Forecast (Ridge)',
             color='#34495e', linewidth=3)
    plt.title('Wind Speed Forecast with Ridge Regression', fontsize=18)
    plt.xlabel('Date')
    plt.ylabel('Wind Speed (m/s)')
    plt.legend(frameon=True, fancybox=True, shadow=True)
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPH_FOLDER, "wind_graph.png"),
                dpi=300, bbox_inches='tight')
    plt.close()
    
    
    # Comprehensive graph
    fig, ax1 = plt.subplots()
    ax1.plot(all_dates, historical_temps + forecast_temps, 'o-',
             color='#e74c3c', label='Temperature (°C)')
    ax1.set_ylabel('Temperature (°C)', color='#e74c3c', fontsize=14)
    ax1.tick_params(axis='y', labelcolor='#e74c3c')
    ax2 = ax1.twinx()
    ax2.plot(all_dates, historical_humidities + forecast_hum, 's--',
             color='#3498db', label='Humidity (%)')
    ax2.set_ylabel('Humidity (%)', color='#3498db', fontsize=14)
    ax2.tick_params(axis='y', labelcolor='#3498db')
    plt.title('Comprehensive Weather Forecast with ML Models', fontsize=20, pad=20)
    plt.xlabel('Date')
    fig.tight_layout()
    plt.savefig(os.path.join(GRAPH_FOLDER, "comprehensive_graph.png"),
                dpi=300, bbox_inches='tight')
    plt.close()



# Fixed historical data
historical_temps = [16.5, 17.8, 18.2, 19.0, 20.1, 21.3, 22.0,21.5, 23.2, 24.1, 23.8, 25.0]
historical_humidities = [72, 68, 65, 62, 58, 55, 52, 50, 48, 45, 42, 40]
historical_wind_speeds = [2.8, 3.5, 4.2, 4.8, 5.5, 6.0, 5.8, 5.2, 4.9, 4.5, 4.0, 3.7]
historical_wind_dirs = [90, 135, 180, 225, 270, 315, 0, 45, 90, 135, 180, 225]


# ################################################################################################################################################################
# The actual OpenWeatherMap API section
# To use: Uncomment the import lines at the top of the file and put your API_KEY
# ################################################################################################################################################################
# To get real data (enable if you have an API Key):
#import urllib.request
#import json

# def update_from_api(city="Tehran", api_key="YOUR_API_KEY_HERE"):
#     """
#     Get real-time forecast from OpenWeatherMap and replace historical data
#     To enable: Open the imports at the top of the file and insert your key
#     """
#     url = f"http://api.openweathermap.org/data/2.5/forecast?q={city}&appid={api_key}&units=metric"
#     try:
#         response = urllib.request.urlopen(url)
#         data = json.loads(response.read().decode())
        
#         # Here you can extract real data and replace it in historical lists 
#         print("Real data received from OpenWeatherMap.")
#         # Example: Replace temperature, humidity, etc. from the past/future 5 days
#         # (requires further processing)
#     except Exception as e:
#         print("Error:", e)
#################################################################################################################################################################

# Main program execution
print(f"{Colors.BOLD}{Colors.HEADER}Training machine learning and prediction models...{Colors.END}\n")

forecast = predict_weather_ml(historical_temps, historical_humidities,
                             historical_wind_speeds, historical_wind_dirs,
                             days_to_predict=3)

if isinstance(forecast, str):                                                       # If there was an error
    print(f"{Colors.RED}{forecast}{Colors.END}")
else:
    print_colored_table(forecast)                                                   # Display colored table
    plot_graphs(historical_temps, historical_humidities,
                             historical_wind_speeds, forecast)
    print(f"{Colors.GREEN}{Colors.BOLD} 4 graphs saved in folder '{GRAPH_FOLDER}'!{Colors.END}")
    print(f"{Colors.CYAN} temperature_graph.png\n"
          f" humidity_graph.png\n"
          f" wind_graph.png\n"
          f" comprehensive_graph.png{Colors.END}")

print(f"\n{Colors.BOLD}{Colors.YELLOW}Weather forecasting project successfully launched!{Colors.END}")