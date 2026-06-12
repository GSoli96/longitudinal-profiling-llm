from selenium import webdriver
from selenium.webdriver.common.by import By
import time
import json
import csv
import os

driver = webdriver.Chrome()
url = 'https://inps.it/servizi/CVDirigentiFE'

driver.get(url)
time.sleep(5)

print("Loading all profiles...")

while True:
    try:
        nextBtn = driver.find_element(By.CSS_SELECTOR, '#caricaAltro')
        driver.execute_script("arguments[0].scrollIntoView({behavior: 'smooth', block: 'center'});", nextBtn)
        time.sleep(1)
        nextBtn.click()
    except Exception as e:
        print(f"[INFO] No more button to click")
        break

# Collect all names and hrefs
profiles = []
links = driver.find_elements(By.CSS_SELECTOR, "a.dirName")
print(f"[INFO] Found {len(links)} profiles.")
for link in links:
    name = link.text
    href = link.get_attribute("href")
    profiles.append({"name": name, "href": href})

# Prepare files for real-time saving
json_path = 'profiles.json'
csv_path = 'profiles.csv'
csv_header_written = False

def save_realtime(profile):
    # Append to JSON
    if not os.path.exists(json_path):
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump([profile], f, ensure_ascii=False, indent=2)
    else:
        with open(json_path, 'r+', encoding='utf-8') as f:
            data = json.load(f)
            data.append(profile)
            f.seek(0)
            json.dump(data, f, ensure_ascii=False, indent=2)

    # Append to CSV
    global csv_header_written
    with open(csv_path, 'a', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=profile.keys())
        if not csv_header_written:
            writer.writeheader()
            csv_header_written = True
        writer.writerow(profile)

# Visit each profile
for index, profile in enumerate(profiles, 1):
    print(f"\n[PROCESSING] ({index}/{len(profiles)}) {profile['name']}")

    driver.get(profile["href"])
    time.sleep(5)

    try:
        profile["description"] = driver.find_element(By.CSS_SELECTOR,'div.sirio-filter-title').text
    except:
        profile["description"] = None

    try:
        cv_url = driver.find_element(By.ID, 'cv_matricola').get_attribute("href")
    except:
        cv_url = None
    profile["Curriculum_vitae"] = cv_url

    print("  - Extracting attachments...")
    def extract_docs(label):
        try:
            links = driver.find_elements(By.XPATH, f"//th[contains(normalize-space(.), '{label}')]/following-sibling::td//a")
            return ", ".join([link.get_attribute("href") for link in links]) or None
        except:
            return None

    profile["Atto_di_Conferimento_dell_Incarico"] = extract_docs("Atto di Conferimento")
    profile["Dichiarazione_dInconferibilita"] = extract_docs("Inconferibilit")
    profile["Dichiarazione_dIncompatibilità"] = extract_docs("Incompatibilit")
    profile["Dichiarazione_di_Altre_CaricheOrIncarichi"] = extract_docs("Dichiarazione di Altre Cariche")                             
    profile["Dichiarazione dei Redditi"] = extract_docs("Dichiarazione dei Redditi")                             
    profile["Patrimonio e Funzioni"] = extract_docs("Patrimonio e Funzioni")                             
    profile["Redditi Patrimonio Coniuge e Parenti Entro "] = extract_docs("Redditi Patrimonio Coniuge e Parenti Entro")                             

    if cv_url:
        print("  - Visiting CV page...")
        driver.get(cv_url)
        time.sleep(5)

        print("  - Extracting CV fields...")
        try:
            dt_elements = driver.find_elements(By.CSS_SELECTOR, "#HelpSchedaServizioContenuti dt.dtInterno")
            for dt in dt_elements:
                try:
                    key = dt.text.strip().replace("’", "").replace("'", "").replace(" ", "_")
                    dd = dt.find_element(By.XPATH, "following-sibling::dd[1]")
                    value = dd.text.strip()
                    if value and value != "-":
                        profile[key] = value
                except Exception as e:
                    print(f"    [!] Skipping field due to error: {e}")
        except Exception as e:
            print(f"    [!] Failed to extract CV fields: {e}")

    # Save after each profile
    save_realtime(profile)
    print("  - Saved to JSON and CSV.")

print("\n✅ Scraping complete. All data saved.")
