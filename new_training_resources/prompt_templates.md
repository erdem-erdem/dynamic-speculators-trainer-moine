# Prompt templates (formal_structured) and rendered examples

Three phrasing variants per sub-domain, chosen by `template_id = blake2b(id) % 3`. All ask for plan/reasoning → artifact → explanation. Source content is inserted verbatim. Templates live in `config.yaml` (`templates`).

## sql

### variant 0

````text
You are given the following SQLite database schema:

{schema}
{knowledge}
Question: {question}

Write the SQL query that answers the question. First explain your reasoning step by step: which tables and columns are needed, how they are joined, and what filtering, grouping or ordering is required. Then give the final query in a ```sql block, and finish by explaining briefly how the query works.
````

### variant 1

````text
Below is the schema of a SQLite database.

{schema}
{knowledge}
Task: {question}

Translate this request into a SQL query. Start by reasoning through it step by step: identify the relevant tables and columns, decide which joins, filters, aggregations and ordering are needed, and note any edge cases. Then write the complete query in a ```sql code block, and end with a short explanation of how the query produces the answer.
````

### variant 2

````text
Consider this SQLite database:

{schema}
{knowledge}
A user asks: {question}

Work out the SQL query that answers this. Begin with a step-by-step plan covering the tables and columns involved, how they relate and are joined, and the conditions, grouping and sorting required. Next, present the final query in a ```sql block. Finally, walk through the query and explain how each part contributes to the result.
````

### five rendered examples (sql)

#### formal_structured-sql-synsql-2431545 (template 0)

````text
You are given the following SQLite database schema:

CREATE TABLE "countries" (
  "country_id" INTEGER /* Unique identifier for each country */,
  "name" TEXT /* Name of the country */,
  "region_id" INTEGER /* Reference to the region the country belongs to */,
  "population" INTEGER /* Population of the country */,
  "area" REAL /* Area of the country in square kilometers */,
  "capital" TEXT /* Capital city of the country */,
  "currency" TEXT /* Primary currency of the country */,
  "language" TEXT /* Primary language of the country */,
  "government" TEXT /* Type of government of the country */,
  "last_updated" TEXT /* Timestamp of the last update to the country data */,
  PRIMARY KEY ("country_id"), 
  CONSTRAINT fk_countries_region_id FOREIGN KEY ("region_id") REFERENCES regions ("region_id")
)

CREATE TABLE "regions" (
  "region_id" INTEGER /* Unique identifier for each region */,
  "name" TEXT /* Name of the region */,
  "population" INTEGER /* Population of the region */,
  "area" REAL /* Area of the region in square kilometers */,
  "last_updated" TEXT /* Timestamp of the last update to the region data */,
  PRIMARY KEY ("region_id")
)

CREATE TABLE "energy_consumption" (
  "energy_id" INTEGER /* Unique identifier for each energy consumption record */,
  "country_id" INTEGER /* ID of the country the energy consumption data belongs to */,
  "electricity" REAL /* Electricity consumption */,
  "year" INTEGER /* Year the data was recorded */,
  "source_id" INTEGER /* ID of the data source */,
  "unit" TEXT /* Unit of measurement for the electricity consumption */,
  "last_updated" TEXT /* Timestamp of the last update to the energy consumption data */,
  "notes" TEXT /* Additional notes or context about the energy consumption data */,
  PRIMARY KEY ("energy_id"), 
  CONSTRAINT fk_energy_consumption_country_id FOREIGN KEY ("country_id") REFERENCES countries ("country_id"), 
  CONSTRAINT fk_energy_consumption_source_id FOREIGN KEY ("source_id") REFERENCES data_sources ("source_id")
)

CREATE TABLE "agricultural_land" (
  "agland_id" INTEGER /* Unique identifier for each agricultural land record */,
  "country_id" INTEGER /* ID of the country the agricultural land data belongs to */,
  "agland" REAL /* Agricultural land usage */,
  "year" INTEGER /* Year the data was recorded */,
  "source_id" INTEGER /* ID of the data source */,
  "unit" TEXT /* Unit of measurement for the agricultural land */,
  "last_updated" TEXT /* Timestamp of the last update to the agricultural land data */,
  "notes" TEXT /* Additional notes or context about the agricultural land data */,
  PRIMARY KEY ("agland_id"), 
  CONSTRAINT fk_agricultural_land_source_id FOREIGN KEY ("source_id") REFERENCES data_sources ("source_id"), 
  CONSTRAINT fk_agricultural_land_country_id FOREIGN KEY ("country_id") REFERENCES countries ("country_id")
)

CREATE TABLE "emissions" (
  "emission_id" INTEGER /* Unique identifier for each emission record */,
  "country_id" INTEGER /* ID of the
…[truncated for this document]…
age_user_id FOREIGN KEY ("user_id") REFERENCES users ("user_id")
)

CREATE TABLE "research_projects" (
  "project_id" INTEGER /* Unique identifier for each research project */,
  "name" TEXT /* Name of the research project */,
  "description" TEXT /* Description of the research project */,
  "start_date" TEXT /* Start date of the research project */,
  "end_date" TEXT /* End date of the research project */,
  "lead_researcher" TEXT /* Lead researcher of the project */,
  "budget" INTEGER /* Budget allocated for the project */,
  "status" TEXT /* Status of the project (e.g., ongoing, completed) */,
  "last_updated" TEXT /* Timestamp of the last update to the project data */,
  PRIMARY KEY ("project_id")
)

CREATE TABLE "project_data" (
  "project_data_id" INTEGER /* Unique identifier for each project data usage event */,
  "project_id" INTEGER /* ID of the research project using the data */,
  "country_id" INTEGER /* ID of the country the data belongs to */,
  "data_type" TEXT /* Type of data used (e.g., energy consumption, emissions) */,
  "usage_date" TEXT /* Date when the data was used */,
  "source_id" INTEGER /* ID of the data source */,
  "notes" TEXT /* Additional notes or context about the project data usage event */,
  PRIMARY KEY ("project_data_id"), 
  CONSTRAINT fk_project_data_source_id FOREIGN KEY ("source_id") REFERENCES data_sources ("source_id"), 
  CONSTRAINT fk_project_data_country_id FOREIGN KEY ("country_id") REFERENCES countries ("country_id")
)

Question: I want to know the names of countries, their regions, total energy consumption, and total emissions, ranked within their respective regions by energy consumption and emissions in descending order.

Write the SQL query that answers the question. First explain your reasoning step by step: which tables and columns are needed, how they are joined, and what filtering, grouping or ordering is required. Then give the final query in a ```sql block, and finish by explaining briefly how the query works.
````

#### formal_structured-sql-synsql-2004817 (template 1)

````text
Below is the schema of a SQLite database.

CREATE TABLE "purchase_orders" (
  "po_id" INTEGER /* Unique identifier for each purchase order */,
  "buyer_po_no" TEXT /* Purchase order number from the buyer */,
  "quantity" INTEGER /* Quantity of items ordered */,
  "country" INTEGER /* Country of the buyer */,
  "lead_time" INTEGER /* Lead time before delivery in days */,
  "delivery_date" TEXT /* Actual delivery date */,
  "estimated_date" TEXT /* Estimated delivery date */,
  "handover_date" TEXT /* Date when the order was handed over */,
  "shipping_mode" INTEGER /* Mode of shipping (e.g., air, sea) */,
  "remarks" TEXT /* Remarks or notes related to the order */,
  "shipping_confirmation_number" INTEGER /* Shipping confirmation number */,
  "delivery_status" INTEGER /* Status of the delivery (e.g., completed, pending) */,
  "cutoff_date" TEXT /* Cut-off date for the order */,
  "manufacture_location_id" INTEGER /* Manufacture location ID */,
  "created_by" INTEGER /* User who created the purchase order */,
  "created_date" TEXT /* Date when the purchase order was created */,
  "updated_by" INTEGER /* User who last updated the purchase order */,
  "updated_date" TEXT /* Date when the purchase order was last updated */,
  "purchase_order_status" TEXT /* Status of the purchase order (e.g., pending, approved, rejected) */,
  PRIMARY KEY ("po_id"), 
  CONSTRAINT fk_purchase_orders_country FOREIGN KEY ("country") REFERENCES countries ("country_id"), 
  CONSTRAINT fk_purchase_orders_delivery_status FOREIGN KEY ("delivery_status") REFERENCES delivery_statuses ("status_id"), 
  CONSTRAINT fk_purchase_orders_shipping_mode FOREIGN KEY ("shipping_mode") REFERENCES shipping_modes ("shipping_mode_id"), 
  CONSTRAINT fk_purchase_orders_manufacture_location_id FOREIGN KEY ("manufacture_location_id") REFERENCES manufacturing_locations ("manufacture_location_id")
)

CREATE TABLE "countries" (
  "country_id" INTEGER /* Unique identifier for each country */,
  "country_name" TEXT /* Name of the country */,
  "country_code" TEXT /* ISO code of the country */,
  "currency" TEXT /* Currency used in the country */,
  "tax_rate" TEXT /* Tax rate applicable in the country */,
  PRIMARY KEY ("country_id")
)

CREATE TABLE "shipping_modes" (
  "shipping_mode_id" INTEGER /* Unique identifier for each shipping mode */,
  "mode_name" TEXT /* Name of the shipping mode (e.g., air, sea, ground) */,
  "description" TEXT /* Description of the shipping mode */,
  "shipping_cost" TEXT /* Cost associated with the shipping mode */,
  "shipping_time" INTEGER /* Estimated time required for the shipping mode */,
  PRIMARY KEY ("shipping_mode_id")
)

CREATE TABLE "manufacturing_locations" (
  "manufacture_location_id" INTEGER /* Unique identifier for each manufacturing location */,
  "location_name" TEXT /* Name of the manufacturing location */,
  "address" TEXT /* Address of the manufacturing location */,
  "production_capacity" INTEGER /* Production capacity of the manufacturing locatio
…[truncated for this document]…
R /* Reference to the purchase order */,
  "action" TEXT /* Description of the action taken */,
  "log_date" TEXT /* Date when the action was logged */,
  "log_level" TEXT /* Log level (e.g., info, warning, error) */,
  "log_message" TEXT /* Detailed log message */,
  PRIMARY KEY ("log_id"), 
  CONSTRAINT fk_logs_po_id FOREIGN KEY ("po_id") REFERENCES purchase_orders ("po_id"), 
  CONSTRAINT fk_logs_user_id FOREIGN KEY ("user_id") REFERENCES users ("user_id")
)

CREATE TABLE "audit_trail" (
  "audit_id" INTEGER /* Unique identifier for each audit trail entry */,
  "po_id" INTEGER /* Reference to the purchase order */,
  "changed_by" INTEGER /* Reference to the user who made the change */,
  "change_description" TEXT /* Description of the change made */,
  "change_date" TEXT /* Date when the change was made */,
  "change_type" TEXT /* Type of change made (e.g., insert, update, delete) */,
  "change_details" TEXT /* Detailed information about the change made */,
  PRIMARY KEY ("audit_id"), 
  CONSTRAINT fk_audit_trail_changed_by FOREIGN KEY ("changed_by") REFERENCES users ("user_id"), 
  CONSTRAINT fk_audit_trail_po_id FOREIGN KEY ("po_id") REFERENCES purchase_orders ("po_id")
)

Task: I want to analyze the delivery performance of purchase orders by country, shipping mode, and delivery status. Specifically, I need to know the total number of orders, the number of on-time orders, the number of late orders, and the number of unknown orders for each combination of country, shipping mode, and delivery status. Additionally, I would like to see the cumulative count of completed on-time orders for each country, ordered by shipping mode.

Translate this request into a SQL query. Start by reasoning through it step by step: identify the relevant tables and columns, decide which joins, filters, aggregations and ordering are needed, and note any edge cases. Then write the complete query in a ```sql code block, and end with a short explanation of how the query produces the answer.
````

#### formal_structured-sql-synsql-532450 (template 1)

````text
Below is the schema of a SQLite database.

CREATE TABLE "microbes" (
  "microbe_id" INTEGER /* Unique identifier for each microbe */,
  "name" TEXT /* Name of the microbe */,
  "taxID" INTEGER /* Taxonomic identifier */,
  "taxRank" TEXT /* Taxonomic rank (e.g., species, genus) */,
  "genomeSize" INTEGER /* Size of the genome in base pairs */,
  "numReads" INTEGER /* Total number of reads from sequencing */,
  "numUniqueReads" INTEGER /* Number of unique reads */,
  "abundance" REAL /* Relative abundance of the microbe in the sample */,
  "gcContent" REAL /* Percentage of guanine (G) and cytosine (C) nucleotides in the genome */,
  "gcSkew" REAL /* Measure of the difference between the number of G and C nucleotides */,
  "gcBias" REAL /* Measure of GC content bias in the genome */,
  "assemblyMethod" TEXT /* Method used for genome assembly */,
  "assemblyQuality" REAL /* Quality score of the genome assembly */,
  "publicationDate" TEXT /* Date when the microbe's data was published */,
  "status" TEXT /* Status of the microbe's data (e.g., draft, reviewed, published) */,
  PRIMARY KEY ("microbe_id"), 
  CONSTRAINT fk_microbes_taxID FOREIGN KEY ("taxID") REFERENCES taxonomy ("taxID")
)

CREATE TABLE "taxonomy" (
  "taxID" INTEGER /* Unique identifier for each taxonomic entry */,
  "parent_taxID" INTEGER /* Identifier of the parent taxonomic entry */,
  "rank" TEXT /* Taxonomic rank (e.g., species, genus, family) */,
  "name" TEXT /* Name of the taxonomic entry */,
  "lineage" TEXT /* Full taxonomic lineage of the entry */,
  "commonName" TEXT /* Common name of the taxonomic entry */,
  "description" TEXT /* Description or notes about the taxonomic entry */,
  PRIMARY KEY ("taxID")
)

CREATE TABLE "genomic_data" (
  "sequence_id" INTEGER /* Unique identifier for each genomic sequence */,
  "microbe_id" INTEGER /* Reference to the microbe the sequence belongs to */,
  "sequence_data" TEXT /* The genomic sequence data */,
  "sequence_length" INTEGER /* Length of the genomic sequence */,
  "upload_date" TEXT /* Date the sequence was uploaded */,
  "assemblyID" TEXT /* Unique identifier for the assembly version */,
  "sequencingPlatform" TEXT /* Platform used for sequencing */,
  "sequencingMethod" TEXT /* Method used for sequencing */,
  "coverage" REAL /* Sequencing coverage of the genome */,
  "qualityScore" REAL /* Quality score of the genomic sequence */,
  "publicAccess" INTEGER /* Boolean indicating if the sequence is publicly accessible */,
  "source" TEXT /* Source of the genomic data (e.g., NCBI, SRA) */,
  PRIMARY KEY ("sequence_id"), 
  CONSTRAINT fk_genomic_data_microbe_id FOREIGN KEY ("microbe_id") REFERENCES microbes ("microbe_id")
)

CREATE TABLE "read_counts" (
  "read_count_id" INTEGER /* Unique identifier for each read count entry */,
  "sequence_id" INTEGER /* Reference to the genomic sequence */,
  "numReads" INTEGER /* Total number of reads from sequencing */,
  "numUniqueReads" INTEGER /* Number of unique reads */,
  "abundance" REAL /* Relative abundance of the sequence in the sample */,
  "readLength" INTEGER /* Average length of the reads */,
  "qualityScore" REAL /* Quality score of the reads */,
  "alignmentRate" REAL /* Percentage of reads that align to the reference genome */,
  "insertSize" INTEGER /* Average insert size of paired-end reads */,
  "mappingQuality" REAL /* Mapping quality score */,
  PRIMARY KEY ("read_count_id"), 
  CONSTRAINT fk_read_counts_sequence_id FOREIGN KEY ("sequence_id") REFERENCES genomic_data ("sequence_id")
)

CREATE TABLE "users" (
  "user_id" INTEGER /* Unique identifier for each user */,
  "user_name" TEXT /* Full name of the user */,
  "email" TEXT /* Email address of the user */,
  "role" TEXT /* Role of the user (e.g., researcher, analyst, admin) */,
  "institution" TEXT /* Institution the user is affiliated with */,
  "department" TEXT /* Department within the institution */,
  "researchFocus" TEXT /* Research focus or area of expertise */,
  "lastLogin" TEXT /* Date and time of the user's last login */,
  "status" TEXT /* User status (e.g., active, inactive, suspended) */,
  PRIMARY KEY ("user_id")
)

CREATE TABLE "access_logs" (
  "access_id" INTEGER /* Unique identifier for each access event */,
  "sequence_id" INTEGER /* ID of the genomic sequence being accessed */,
  "user_id" INTEGER /* ID of the user accessing the sequence */,
  "access_date" TEXT /* Date when the sequence was accessed */,
  "access_type" TEXT /* Type of access (e.g., view, download, analysis) */,
  "ipAddress" TEXT /* IP address of the user accessing the data */,
  "sessionID" TEXT /* Session identifier for the user's session */,
  "actionDetails" TEXT /* Detailed description of the action performed */,
  "duration" INTEGER /* Duration of the access event in seconds */,
  PRIMARY KEY ("access_id"), 
  CONSTRAINT fk_access_logs_sequence_id FOREIGN KEY ("sequence_id") REFERENCES genomic_data ("sequence_id"), 
  CONSTRAINT fk_access_logs_user_id FOREIGN KEY ("user_id") REFERENCES users ("user_id")
)

Task: Could you please identify the top 3 microbes with the highest average abundance in the sample and list their names?

Translate this request into a SQL query. Start by reasoning through it step by step: identify the relevant tables and columns, decide which joins, filters, aggregations and ordering are needed, and note any edge cases. Then write the complete query in a ```sql code block, and end with a short explanation of how the query produces the answer.
````

#### formal_structured-sql-synsql-426129 (template 0)

````text
You are given the following SQLite database schema:

CREATE TABLE "comic_books" (
  "comic_id" INTEGER /* Unique identifier for each comic book */,
  "publisher_id" INTEGER /* Reference to the publisher of the comic book */,
  "comic_title" TEXT /* Title of the comic book series */,
  "title" TEXT /* Specific title of the comic book (e.g., Filler Bunny) */,
  "issue_number" INTEGER /* Issue number of the comic book */,
  "qty_in_stock" INTEGER /* Quantity of the comic book currently in stock */,
  "cover_image_url" TEXT /* URL to the cover image of the comic book */,
  "publication_date" TEXT /* Date when the comic book was published */,
  "price" REAL /* Price of the comic book */,
  "genre" TEXT /* Genre of the comic book (e.g., superhero, horror, sci-fi) */,
  "age_rating" TEXT /* Age rating of the comic book (e.g., All Ages, Teen, Mature) */,
  PRIMARY KEY ("comic_id"), 
  CONSTRAINT fk_comic_books_publisher_id FOREIGN KEY ("publisher_id") REFERENCES publishers ("publisher_id")
)

CREATE TABLE "publishers" (
  "publisher_id" INTEGER /* Unique identifier for each publisher */,
  "publisher_name" TEXT /* Name of the publisher */,
  "contact_info" TEXT /* Contact information for the publisher */,
  "address" TEXT /* Physical address of the publisher */,
  "phone_number" TEXT /* Phone number of the publisher */,
  "website" TEXT /* Website URL of the publisher */,
  "founded_year" INTEGER /* Year the publisher was founded */,
  PRIMARY KEY ("publisher_id")
)

CREATE TABLE "sales_transactions" (
  "transaction_id" INTEGER /* Unique identifier for each transaction */,
  "comic_id" INTEGER /* ID of the comic book sold */,
  "account_num" INTEGER /* Account number of the retailer or customer */,
  "qty_sold" INTEGER /* Quantity of comic books sold in the transaction */,
  "date_sold" TEXT /* Date and time when the sale occurred */,
  "unit_price" REAL /* Price per unit of the comic book sold */,
  "total_price" REAL /* Total price of the transaction */,
  "payment_method" TEXT /* Method of payment (e.g., credit card, cash) */,
  "status" TEXT /* Status of the transaction (e.g., completed, pending, canceled) */,
  PRIMARY KEY ("transaction_id"), 
  CONSTRAINT fk_sales_transactions_comic_id FOREIGN KEY ("comic_id") REFERENCES comic_books ("comic_id"), 
  CONSTRAINT fk_sales_transactions_account_num FOREIGN KEY ("account_num") REFERENCES accounts ("account_num")
)

CREATE TABLE "accounts" (
  "account_num" INTEGER /* Unique identifier for each account */,
  "account_name" TEXT /* Name of the account (e.g., retailer name) */,
  "account_type" TEXT /* Type of account (e.g., retailer, distributor) */,
  "contact_info" TEXT /* Contact information for the account */,
  "address" TEXT /* Physical address of the account */,
  "phone_number" TEXT /* Phone number of the account */,
  "credit_limit" REAL /* Credit limit for the account */,
  "account_status" TEXT /* Status of the account (e.g., active, inactive) */,
  PRIMARY KEY ("account_num")
)

CREATE TABLE "inventory" (
  "inventory_id" INTEGER /* Unique identifier for each inventory record */,
  "comic_id" INTEGER /* ID of the comic book in inventory */,
  "qty_available" INTEGER /* Quantity of the comic book available in inventory */,
  "reorder_level" INTEGER /* Quantity at which a reorder should be initiated */,
  "last_restock_date" TEXT /* Date when the last restock occurred */,
  "restock_quantity" INTEGER /* Quantity restocked in the last restock */,
  PRIMARY KEY ("inventory_id"), 
  CONSTRAINT fk_inventory_comic_id FOREIGN KEY ("comic_id") REFERENCES comic_books ("comic_id")
)

CREATE TABLE "sales_reports" (
  "report_id" INTEGER /* Unique identifier for each sales report */,
  "report_date" TEXT /* Date of the report */,
  "total_sales" REAL /* Total sales amount for the given date */,
  "total_qty_sold" INTEGER /* Total quantity sold for the given date */,
  "report_type" TEXT /* Type of the report (e.g., daily, monthly, yearly) */,
  "generated_by" TEXT /* User who generated the report */,
  "generated_date" TEXT /* Date when the report was generated */,
  PRIMARY KEY ("report_id")
)

CREATE TABLE "analytics" (
  "analytics_id" INTEGER /* Unique identifier for each analytics record */,
  "date_range" TEXT /* Date range of the analysis */,
  "highest_selling_title" TEXT /* Title of the comic book with the highest sales during the period */,
  "total_revenue" REAL /* Total revenue generated during the period */,
  "report_type" TEXT /* Type of the report (e.g., sales, inventory) */,
  "generated_by" TEXT /* User who generated the report */,
  "generated_date" TEXT /* Date when the report was generated */,
  "average_revenue" REAL /* Average revenue per sale during the period */,
  "most_sold_genre" TEXT /* Genre with the highest sales during the period */,
  PRIMARY KEY ("analytics_id")
)

CREATE TABLE "users" (
  "user_id" INTEGER /* Unique identifier for each user */,
  "user_name" TEXT /* Full name of the user */,
  "email" TEXT /* Email address of the user */,
  "role" TEXT /* Role of the user in the system (e.g., admin, sales, inventory) */,
  "phone_number" TEXT /* Phone number of the user */,
  "address" TEXT /* Physical address of the user */,
  "last_login" TEXT /* Date and time of the last login */,
  "last_logout" TEXT /* Date and time of the last logout */,
  "status" TEXT /* Status of the user (e.g., active, inactive) */,
  PRIMARY KEY ("user_id")
)

External knowledge: - "Most successful" refers to the highest total sales revenue;
- The time period is the year 2023;

Question: What are the titles of the most successful comic books in terms of sales revenue during the last year?

Write the SQL query that answers the question. First explain your reasoning step by step: which tables and columns are needed, how they are joined, and what filtering, grouping or ordering is required. Then give the final query in a ```sql block, and finish by explaining briefly how the query works.
````

#### formal_structured-sql-synsql-1877559 (template 1)

````text
Below is the schema of a SQLite database.

CREATE TABLE "participants" (
  "participant_id" INTEGER /* Unique identifier for each participant */,
  "name" TEXT /* Full name of the participant */,
  "email" TEXT /* Email address of the participant */,
  "phone" TEXT /* Phone number of the participant */,
  "address" TEXT /* Address of the participant */,
  "enrollment_date" TEXT /* Date the participant enrolled in the study */,
  "age" INTEGER /* Age of the participant */,
  "gender" TEXT /* Gender of the participant */,
  "household_size" INTEGER /* Number of people in the participant's household */,
  PRIMARY KEY ("participant_id")
)

CREATE TABLE "products" (
  "product_id" INTEGER /* Unique identifier for each product */,
  "product_code" TEXT /* Product code (e.g., CC, SC) */,
  "product_name" TEXT /* Name of the product */,
  "description" TEXT /* Description of the product */,
  "study_id" TEXT /* Identifier for the study the product is part of */,
  "product_type" TEXT /* Type of air freshener (e.g., spray, gel, solid) */,
  "fragrance" TEXT /* Fragrance of the air freshener */,
  "active_ingredients" TEXT /* Active ingredients in the air freshener */,
  PRIMARY KEY ("product_id")
)

CREATE TABLE "usage_records" (
  "usage_id" INTEGER /* Unique identifier for each usage event */,
  "participant_id" INTEGER /* ID of the participant who used the product */,
  "product_id" INTEGER /* ID of the product used */,
  "usage_date" TEXT /* Date the product was used */,
  "rooms_used" TEXT /* Rooms where the product was used (comma-separated list) */,
  "malodors_eliminated" TEXT /* Types of malodors the product was used to eliminate (comma-separated list) */,
  "reasons_used" TEXT /* Reasons for using the product (comma-separated list) */,
  "satisfaction_rating" TEXT /* Overall satisfaction rating of the product */,
  "residue_rating" TEXT /* Rating of whether the product left residues or wetness behind */,
  "trigger_difficulty" TEXT /* Difficulty in pressing the trigger */,
  "like_count" INTEGER /* Number of likes the usage record received */,
  "comment_count" INTEGER /* Number of comments the usage record received */,
  "comments" TEXT /* Comments provided by the participant */,
  "participant_timestamp" TEXT /* Timestamp when the participant submitted the usage record */,
  "researcher_timestamp" TEXT /* Timestamp when the researcher reviewed the usage record */,
  "utc_timestamp" TEXT /* UTC timestamp of the usage record */,
  "usage_frequency" TEXT /* Frequency of product usage */,
  "usage_duration" TEXT /* Duration of product usage */,
  "odor_intensity" TEXT /* Intensity of the odor eliminated by the product */,
  "elimination_effectiveness" TEXT /* Effectiveness of the product in eliminating odors */,
  "product_condition" TEXT /* Condition of the product at the time of usage (e.g., full, half-full, almost empty) */,
  PRIMARY KEY ("usage_id"), 
  CONSTRAINT fk_usage_records_satisfaction_rating FOREIGN KEY ("satisfaction_rating") REFERENCES ratings ("rating_name"), 
  CONSTRAINT fk_usage_records_product_id FOREIGN KEY ("product_id") REFERENCES products ("product_id"), 
  CONSTRAINT fk_usage_records_residue_rating FOREIGN KEY ("residue_rating") REFERENCES ratings ("rating_name"), 
  CONSTRAINT fk_usage_records_participant_id FOREIGN KEY ("participant_id") REFERENCES participants ("participant_id"), 
  CONSTRAINT fk_usage_records_trigger_difficulty FOREIGN KEY ("trigger_difficulty") REFERENCES ratings ("rating_name")
)

CREATE TABLE "rooms" (
  "room_id" INTEGER /* Unique identifier for each room */,
  "room_name" TEXT /* Name of the room (e.g., Bathroom - Half Bath, Kitchen) */,
  "description" TEXT /* Description of the room */,
  "room_category" TEXT /* Category of the room (e.g., bathroom, kitchen, living room) */,
  PRIMARY KEY ("room_id")
)

CREATE TABLE "malodors" (
  "malodor_id" INTEGER /* Unique identifier for each type of malodor */,
  "malodor_name" TEXT /* Name of the malodor (e.g., Bathroom/Toilet, Greasy/Fried Food Smell) */,
  "description" TEXT /* Description of the malodor */,
  "malodor_category" TEXT /* Category of the malodor (e.g., organic, chemical, food-related) */,
  PRIMARY KEY ("malodor_id")
)

CREATE TABLE "reasons" (
  "reason_id" INTEGER /* Unique identifier for each reason */,
  "reason_name" TEXT /* Name of the reason (e.g., To eliminate odors in the air, To eliminate odors on fabrics) */,
  "description" TEXT /* Description of the reason */,
  "reason_category" TEXT /* Category of the reason (e.g., personal, family, pets) */,
  PRIMARY KEY ("reason_id")
)

CREATE TABLE "ratings" (
  "rating_id" INTEGER /* Unique identifier for each rating */,
  "rating_name" TEXT /* Name of the rating (e.g., Very satisfied, Agree) */,
  "description" TEXT /* Description of the rating */,
  "rating_category" TEXT /* Category of the rating (e.g., satisfaction, effectiveness, ease of use) */,
  PRIMARY KEY ("rating_id")
)

External knowledge: The highest satisfaction rating corresponds to rating_id = 1, which is 'Very satisfied'; The year 2023 is the only year considered for usage records; The smells 'Greasy/Fried Food Smell' are a specific type of malodor.

Task: What are the IDs of participants who are male or female, live with more than two people, used spray air fresheners exclusively in the kitchen or living room to eliminate greasy or fried food smells in 2023, and reported the highest satisfaction rating in more than five usage records?

Translate this request into a SQL query. Start by reasoning through it step by step: identify the relevant tables and columns, decide which joins, filters, aggregations and ordering are needed, and note any edge cases. Then write the complete query in a ```sql code block, and end with a short explanation of how the query produces the answer.
````

## lean

### variant 0

````text
Here is a theorem statement in Lean 4 (with Mathlib):

```lean4
{formal_statement}
```
{informal}
Write a complete Lean 4 proof that replaces `sorry`. First explain the mathematical idea and the proof strategy, then give the full proof in a ```lean4 block, and finish by walking through the key steps and tactics you used.
````

### variant 1

````text
Prove the following Lean 4 theorem (Mathlib is available):

```lean4
{formal_statement}
```
{informal}
Start by describing the mathematics behind the statement and outlining how you will prove it. Then write the complete proof, replacing `sorry`, in a ```lean4 code block. End with an explanation of the main steps and the tactics used.
````

### variant 2

````text
Consider this formal statement written in Lean 4 with Mathlib:

```lean4
{formal_statement}
```
{informal}
Your task is to fill in the proof (replace `sorry`). Begin by explaining what the theorem says and the proof strategy you will follow. Next, give the complete proof in a ```lean4 block. Finally, go through the proof step by step and explain the role of each key tactic.
````

### five rendered examples (lean)

#### formal_structured-lean-lean_workbook-56815 (template 0)

````text
Here is a theorem statement in Lean 4 (with Mathlib):

```lean4
theorem lean_workbook_56815 (x y z : ℝ) :
  Real.sqrt ((x ^ 2) / (4 * x ^ 2 + 4 * y ^ 2 + y * z)) +
      Real.sqrt ((y ^ 2) / (4 * y ^ 2 + 4 * z ^ 2 + z * x)) +
      Real.sqrt ((z ^ 2) / (4 * z ^ 2 + 4 * x ^ 2 + x * y)) ≥
      1 / 2 * (y * (x + z) * (x + y) / (2 * x ^ 2 + (y + z) ^ 2) +
                z * (x + y) * (y + z) / (2 * y ^ 2 + (z + x) ^ 2) +
                x * (y + z) * (z + x) / (2 * z ^ 2 + (x + y) ^ 2))  :=  by sorry
```

Original informal text (for reference): prove that \n $\sqrt {{\frac {{x}^{2}}{4\,{x}^{2}+4\,{y}^{2}+yz}}}+\sqrt {{\frac {{y}^{2}}{4\,{y}^{2}+4\,{z}^{2}+zx}}}+\sqrt {{\frac {{z}^{2}}{4\,{z}^{2}+4\,{x}^{2}+xy}}}\geq \frac{1}{2}\sum{\,{\frac { \left( z+x \right) \left( x+y \right) }{2\,{x}^{2}+ \left( y+z \right) ^{2}}}}$

Write a complete Lean 4 proof that replaces `sorry`. First explain the mathematical idea and the proof strategy, then give the full proof in a ```lean4 block, and finish by walking through the key steps and tactics you used.
````

#### formal_structured-lean-lean_workbook-99858 (template 0)

````text
Here is a theorem statement in Lean 4 (with Mathlib):

```lean4
theorem lean_workbook_plus_42537  (x j : ℝ)
  (h₀ : x ≠ 1)
  (h₁ : j ≠ 0) :
  1 / (1 - x) - x = 1 + x^2 / (1 - x)   :=  by sorry
```

Original informal text (for reference): Note that $\frac{1}{1-x_j}-x_j=1+\frac{{x_j}^2}{1-x_j}$

Write a complete Lean 4 proof that replaces `sorry`. First explain the mathematical idea and the proof strategy, then give the full proof in a ```lean4 block, and finish by walking through the key steps and tactics you used.
````

#### formal_structured-lean-lean_workbook-38441 (template 2)

````text
Consider this formal statement written in Lean 4 with Mathlib:

```lean4
theorem lean_workbook_38441 (x y : ℝ) (hx : x ≠ 0) (hy : y ≠ 0) : (x^3 / (x^2 + y^2)) ≥ x - (1/2 * y)  :=  by sorry
```

Original informal text (for reference): $\frac{x^3}{x^2+y^2} \geq x-\frac{1}{2}y$

Your task is to fill in the proof (replace `sorry`). Begin by explaining what the theorem says and the proof strategy you will follow. Next, give the complete proof in a ```lean4 block. Finally, go through the proof step by step and explain the role of each key tactic.
````

#### formal_structured-lean-lean_workbook-91549 (template 2)

````text
Consider this formal statement written in Lean 4 with Mathlib:

```lean4
theorem lean_workbook_plus_34228 (a b : ℝ) (ha : 0 < a) (hb : 0 < b) (hab : 4 / (a + b) + 1 / b = 1) : a * (2 * b - 3) ≤ 9   :=  by sorry
```

Original informal text (for reference): Let $a,b>0$ such that $\frac{4}{a+b}+\frac{1}{b}=1 $. Prove that $a(2b-3)\leq 9$

Your task is to fill in the proof (replace `sorry`). Begin by explaining what the theorem says and the proof strategy you will follow. Next, give the complete proof in a ```lean4 block. Finally, go through the proof step by step and explain the role of each key tactic.
````

#### formal_structured-lean-lean_workbook-73567 (template 0)

````text
Here is a theorem statement in Lean 4 (with Mathlib):

```lean4
theorem lean_workbook_plus_16246 (a b c : ℝ) :
  a^2 / (1 + 2 * a * b) + b^2 / (1 + 2 * b * c) + c^2 / (1 + 2 * c * a) ≥
    a / (a * b + b + 1) + b / (b * c + c + 1) + c / (c * a + a + 1)   :=  by sorry
```

Original informal text (for reference): prove: \n$ \frac {a^2}{1 + 2ab} + \frac {b^2}{1 + 2bc} + \frac {c^2}{1 + 2ca } \geq \frac {a}{ab + b + 1} + \frac {b}{bc + c + 1 } + \frac {c}{ca + a + 1}$

Write a complete Lean 4 proof that replaces `sorry`. First explain the mathematical idea and the proof strategy, then give the full proof in a ```lean4 block, and finish by walking through the key steps and tactics you used.
````

## tikz

### variant 0

````text
Write a complete, compilable LaTeX document that uses TikZ to draw the figure described below.

Figure description: {description}
{caption}
First describe your plan for the figure (the shapes, coordinates, colors, labels and layout). Then give the full code in a ```latex block, and finish by explaining the main parts of the code.
````

### variant 1

````text
I need a TikZ figure that matches this description:

{description}
{caption}
Please create it as a complete, standalone LaTeX document. Start by planning the drawing: the elements it contains, their positions and coordinates, styles, colors and labels. Then provide the full compilable code in a ```latex code block, and conclude by explaining how the main parts of the code produce the figure.
````

### variant 2

````text
Reproduce the following figure using LaTeX and TikZ.

Description of the figure: {description}
{caption}
Begin by laying out your approach: which TikZ elements, coordinates, styles and labels you will use and how the figure is organized. Next, write a complete, compilable LaTeX document in a ```latex block. Finally, explain the key parts of the code and how they create each element of the figure.
````

### five rendered examples (tikz)

#### formal_structured-tikz-datikz_v4-348830 (template 1)

````text
I need a TikZ figure that matches this description:

A sequence of nodes labeled \( \mathbf{u}^{(0)} \), \( \mathbf{u}^{(1)} \), ..., up to \( \mathbf{u}^{(n)} \) is arranged horizontally. Each node is connected by a thick black arrow pointing rightwards, indicating a directed relationship. The nodes are evenly spaced along a straight horizontal line, with no additional labels or decorations present.

Please create it as a complete, standalone LaTeX document. Start by planning the drawing: the elements it contains, their positions and coordinates, styles, colors and labels. Then provide the full compilable code in a ```latex code block, and conclude by explaining how the main parts of the code produce the figure.
````

#### formal_structured-tikz-datikz_v4-259276 (template 2)

````text
Reproduce the following figure using LaTeX and TikZ.

Description of the figure: A dashed circle with a radius extending from the center to the right side of the image, labeled "r roots in D" at its center. Inside this circle, there are five evenly spaced crosses labeled with κ, positioned at approximately 60-degree intervals around the circumference. Outside the dashed circle, another dashed circle extends to the left, labeled "p roots in U" at its center. This outer circle also contains five evenly spaced crosses labeled with κ, positioned similarly at approximately 60-degree intervals around the circumference. Additionally, two more crosses labeled with κ are placed outside the outer circle, one near the top right corner and another near the bottom right corner.
Original caption: Illustration of Lemma \reflem2:hersh

Begin by laying out your approach: which TikZ elements, coordinates, styles and labels you will use and how the figure is organized. Next, write a complete, compilable LaTeX document in a ```latex block. Finally, explain the key parts of the code and how they create each element of the figure.
````

#### formal_structured-tikz-datikz_v4-79067 (template 1)

````text
I need a TikZ figure that matches this description:

A diagram illustrating a φ-cyclic permutation transformation. On the left side, there are four vertical lines labeled \(a_1\), \(a_2\), \(a_3\), and \(a_4\) from top to bottom. Below these lines, there are five circles arranged horizontally, each connected by blue lines forming a cycle. The first circle in the sequence is colored yellow, the second and fourth are red, and the third and fifth are white. The circles are connected in a clockwise manner, starting from the yellow circle, which is connected to the red circle, then to the white circle, back to the yellow circle, and finally to the red circle again. On the right side, the same structure is shown but with the circles permuted according to the φ-cyclic permutation. The yellow circle remains in the same position, while the red circles move one step clockwise, and the white circles remain unchanged. The transformation is indicated by an arrow labeled "φ-cyclic permutation" pointing from the left to the right.
Original caption: $\phi$-cyclic permutation for graph automorphism.

Please create it as a complete, standalone LaTeX document. Start by planning the drawing: the elements it contains, their positions and coordinates, styles, colors and labels. Then provide the full compilable code in a ```latex code block, and conclude by explaining how the main parts of the code produce the figure.
````

#### formal_structured-tikz-datikz_v4-276076 (template 2)

````text
Reproduce the following figure using LaTeX and TikZ.

Description of the figure: A blue wavy line starts from the bottom left corner of a red square and curves upwards, then to the right, and finally downwards towards the bottom right corner of the square. The line is slightly offset from the edges of the square. Four black vertical arrows are positioned along the line, each pointing upwards, indicating direction or movement. The arrows are evenly spaced and aligned vertically with respect to the line. The red square is outlined with a thick border, and its corners are sharp and well-defined. The background is white, providing contrast to the red square and blue line.
Original caption: Some underlying and fixed $\cA$-modules of $\cAC_1$

Begin by laying out your approach: which TikZ elements, coordinates, styles and labels you will use and how the figure is organized. Next, write a complete, compilable LaTeX document in a ```latex block. Finally, explain the key parts of the code and how they create each element of the figure.
````

#### formal_structured-tikz-datikz_v4-276677 (template 2)

````text
Reproduce the following figure using LaTeX and TikZ.

Description of the figure: A diagram consists of two intersecting lines forming an X shape, each line labeled with "(2)" near its midpoint. The lines are slightly curved and extend upwards and downwards from the intersection point. Below the intersection, the text "$F_{\overline{321}}$" is written in a standard font, positioned centrally beneath the intersection. The entire figure is enclosed within a bounding box, with no additional elements or annotations outside the lines and text.

Begin by laying out your approach: which TikZ elements, coordinates, styles and labels you will use and how the figure is organized. Next, write a complete, compilable LaTeX document in a ```latex block. Finally, explain the key parts of the code and how they create each element of the figure.
````

## persona_roleplay system message

````text
You are role-playing as the character described below. Stay in character and answer the user's message in their voice.

{character profile}
````
