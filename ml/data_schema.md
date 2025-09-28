# Data Schema

## internships.csv
- internship_id (string): Unique identifier
- title (string): Internship title
- description (string): Detailed description
- skills (string): Comma-separated list of skills
- sector (string): Industry sector
- location (string): Location name
- location_lat (float): Latitude
- location_lon (float): Longitude  
- remote_flag (boolean): Whether remote work is allowed
- required_edu (enum): "high_school", "undergrad", "masters", "phd"
- posted_at (datetime): When posted
- deadline (datetime): Application deadline
- popularity_score (float): 0-1 normalized popularity

## profiles.csv
- user_id (string): Unique identifier
- education (string): Highest education level
- skills (string): Comma-separated user skills
- sectors (string): Comma-separated preferred sectors
- locations (string): Comma-separated preferred locations
- device_lang (string): Device language code
- created_at (datetime): Profile creation time

## interactions.csv
- user_id (string): User identifier
- internship_id (string): Internship identifier  
- event_type (enum): "impression", "click", "view", "save", "apply", "interview", "offer"
- timestamp (datetime): When event occurred