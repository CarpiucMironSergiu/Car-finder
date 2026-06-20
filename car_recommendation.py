import pandas as pd
import numpy as np
import os
import urllib.request
import time
import re
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from difflib import SequenceMatcher

# ============================================================================
# CONSTANTE ȘI CONFIGURARE
# ============================================================================

DATASET_URL = "https://raw.githubusercontent.com/alexeygrigorev/mlbookcamp-code/master/chapter-02-car-price/data.csv"
LOCAL_FILE = "data.csv"

# Branduri considerate de lux/premium
LUXURY_BRANDS = {
    'bmw', 'mercedes-benz', 'audi', 'lexus', 'cadillac', 'porsche', 'infiniti', 'acura', 
    'lincoln', 'land rover', 'jaguar', 'bentley', 'aston martin', 'lamborghini', 'ferrari', 
    'maserati', 'rolls-royce', 'tesla', 'lotus', 'bugatti', 'genesis', 'volvo'
}

# Alias-uri pentru fuzzy matching de brand-uri (OPTIMIZARE 2)
BRAND_ALIASES = {
    'beamer': 'bmw',
    'merc': 'mercedes-benz',
    'vw': 'volkswagen',
    'benz': 'mercedes-benz',
    'bm': 'bmw',
    'merc-benz': 'mercedes-benz',
    'dacia': 'dacia',
    'skoda': 'skoda'
}

# ============================================================================
# SISTEM DE LOGGING (OPTIMIZARE 3)
# ============================================================================

class ColoredLogger:
    """Logger cu culori ANSI pentru terminal."""
    COLORS = {
        'HEADER': '\033[95m',
        'BLUE': '\033[94m',
        'CYAN': '\033[96m',
        'GREEN': '\033[92m',
        'YELLOW': '\033[93m',
        'RED': '\033[91m',
        'END': '\033[0m',
        'BOLD': '\033[1m'
    }
    
    def __init__(self):
        self.logs = []
    
    def log(self, message, level='INFO', color='CYAN'):
        """Înregistrează și afișează un mesaj colorat."""
        timestamp = time.strftime("%H:%M:%S")
        colored_msg = f"{self.COLORS[color]}[{timestamp}] {message}{self.COLORS['END']}"
        print(colored_msg)
        self.logs.append(message)

logger = ColoredLogger()

# ============================================================================
# FUNCȚII AUXILIARE
# ============================================================================

def is_colab():
    """Detectează dacă scriptul este rulat în Google Colab sau într-un mediu Jupyter."""
    try:
        import IPython
        return IPython.get_ipython() is not None
    except Exception:
        return False

def descarca_date():
    """Descarcă setul de date dacă nu există local."""
    if not os.path.exists(LOCAL_FILE):
        logger.log("Descărcăm setul complet de date auto de pe GitHub...", color='YELLOW')
        try:
            opener = urllib.request.build_opener()
            opener.addheaders = [('User-agent', 'Mozilla/5.0')]
            urllib.request.install_opener(opener)
            urllib.request.urlretrieve(DATASET_URL, LOCAL_FILE)
            logger.log("Descărcare finalizată cu succes!", color='GREEN')
        except Exception as e:
            logger.log(f"Nu s-a putut descărca: {e}. Folosim fallback dataset.", color='YELLOW')

def obtine_dataset():
    """Încarcă datele și returnează un DataFrame curățat."""
    descarca_date()
    
    try:
        df_raw = pd.read_csv(LOCAL_FILE)
        logger.log(f"Dataset încărcat: {len(df_raw)} mașini", color='GREEN')
    except Exception:
        logger.log("Folosim fallback dataset integrat (30 modele)...", color='YELLOW')
        # Fallback dataset bogat cu 30 mașini, incluzând hibrizi și electrice
        fallback_data = {
            'Make': [
                'Toyota', 'Honda', 'BMW', 'Ford', 'Dacia', 'Tesla', 'Porsche', 'Chevrolet', 'Ford', 'Toyota',
                'Hyundai', 'Mercedes-Benz', 'Mazda', 'Volkswagen', 'Jeep', 'Audi', 'Lexus', 'Kia', 'Renault', 'Dacia',
                'Honda', 'Ford', 'Chevrolet', 'Volvo', 'BMW', 'Subaru', 'Toyota', 'Nissan', 'Hyundai', 'Volvo'
            ],
            'Model': [
                'RAV4', 'Civic', 'Seria 3', 'Mustang', 'Duster', 'Model 3', '911 Carrera', 'Bolt EV', 'F-150', 'Prius',
                'Tucson', 'E-Class', 'CX-5', 'Golf GTI', 'Wrangler', 'A4', 'RX', 'EV6', 'Zoe', 'Spring',
                'CR-V', 'Explorer', 'Corvette', 'XC90', 'i4', 'Outback', 'Aygo', 'Leaf', 'Ioniq 5', 'XC40 Recharge'
            ],
            'MSRP': [
                28000, 22000, 45000, 55000, 18000, 43000, 120000, 26000, 38000, 27000,
                26500, 56000, 29000, 24000, 35000, 39000, 48000, 48500, 32000, 19500,
                31000, 36000, 65000, 57000, 52000, 28500, 15000, 29000, 41500, 53000
            ],
            'Engine HP': [
                203, 158, 255, 450, 115, 283, 379, 200, 290, 121,
                187, 255, 187, 147, 285, 201, 295, 320, 135, 45,
                190, 300, 490, 400, 335, 182, 72, 147, 225, 402
            ],
            'Engine Fuel Type': [
                'regular unleaded', 'regular unleaded', 'premium unleaded (recommended)', 'premium unleaded (required)', 'diesel',
                'electric', 'premium unleaded (required)', 'electric', 'flex-fuel (unleaded/E85)', 'hybrid',
                'regular unleaded', 'premium unleaded (required)', 'regular unleaded', 'regular unleaded', 'regular unleaded',
                'premium unleaded (recommended)', 'premium unleaded (recommended)', 'electric', 'electric', 'electric',
                'regular unleaded', 'regular unleaded', 'premium unleaded (required)', 'regular unleaded', 'electric',
                'regular unleaded', 'regular unleaded', 'electric', 'electric', 'electric'
            ],
            'Transmission Type': [
                'AUTOMATIC', 'AUTOMATIC', 'AUTOMATIC', 'MANUAL', 'MANUAL',
                'DIRECT_DRIVE', 'AUTOMATIC', 'DIRECT_DRIVE', 'AUTOMATIC', 'AUTOMATIC',
                'AUTOMATIC', 'AUTOMATIC', 'AUTOMATIC', 'MANUAL', 'MANUAL',
                'AUTOMATIC', 'AUTOMATIC', 'DIRECT_DRIVE', 'DIRECT_DRIVE', 'DIRECT_DRIVE',
                'AUTOMATIC', 'AUTOMATIC', 'AUTOMATIC', 'AUTOMATIC', 'DIRECT_DRIVE',
                'AUTOMATIC', 'MANUAL', 'DIRECT_DRIVE', 'DIRECT_DRIVE', 'DIRECT_DRIVE'
            ],
            'Driven_Wheels': [
                'all wheel drive', 'front wheel drive', 'rear wheel drive', 'rear wheel drive', 'all wheel drive',
                'all wheel drive', 'rear wheel drive', 'front wheel drive', 'all wheel drive', 'front wheel drive',
                'front wheel drive', 'all wheel drive', 'all wheel drive', 'front wheel drive', 'four wheel drive',
                'front wheel drive', 'all wheel drive', 'all wheel drive', 'front wheel drive', 'front wheel drive',
                'all wheel drive', 'all wheel drive', 'rear wheel drive', 'all wheel drive', 'rear wheel drive',
                'all wheel drive', 'front wheel drive', 'front wheel drive', 'rear wheel drive', 'all wheel drive'
            ],
            'Number of Doors': [
                4, 4, 4, 2, 4, 4, 2, 4, 4, 4,
                4, 4, 4, 4, 2, 4, 4, 4, 4, 4,
                4, 4, 2, 4, 4, 4, 4, 4, 4, 4
            ],
            'Vehicle Size': [
                'Midsize', 'Compact', 'Midsize', 'Midsize', 'Compact', 'Midsize', 'Compact', 'Compact', 'Large', 'Compact',
                'Compact', 'Midsize', 'Compact', 'Compact', 'Midsize', 'Compact', 'Midsize', 'Midsize', 'Compact', 'Compact',
                'Compact', 'Large', 'Midsize', 'Large', 'Midsize', 'Midsize', 'Compact', 'Compact', 'Midsize', 'Compact'
            ],
            'Vehicle Style': [
                '4dr SUV', 'Sedan', 'Sedan', 'Coupe', '4dr SUV', 'Sedan', 'Coupe', '4dr Hatchback', 'Crew Cab Pickup', '4dr Hatchback',
                '4dr SUV', 'Sedan', '4dr SUV', '2dr Hatchback', '2dr SUV', 'Sedan', '4dr SUV', '4dr SUV', '4dr Hatchback', '4dr Hatchback',
                '4dr SUV', '4dr SUV', 'Coupe', '4dr SUV', 'Sedan', 'Wagon', '4dr Hatchback', '4dr Hatchback', '4dr SUV', '4dr SUV'
            ],
            'Market Category': [
                'Crossover Reliable', 'Economy Reliable', 'Luxury Performance', 'High-Performance', 'Economy Off-Road',
                'Electric Innovative', 'Luxury High-Performance', 'Electric Economy', 'Flex Fuel Utility', 'Hybrid Economy Reliable',
                'Crossover Reliable', 'Luxury Comfort', 'Crossover Reliable', 'Hatchback Sport', 'Off-Road Adventure',
                'Luxury Comfort', 'Hybrid Luxury Crossover', 'Electric Performance', 'Electric Economy', 'Electric Economy',
                'Crossover Hybrid Reliable', 'Crossover Utility', 'High-Performance Sport', 'Luxury Hybrid SUV', 'Electric Luxury',
                'Wagon Crossover', 'Economy Compact', 'Electric Economy', 'Electric Innovative', 'Electric Luxury SUV'
            ],
            'highway MPG': [
                35, 40, 36, 24, 48, 130, 24, 110, 25, 50,
                32, 31, 30, 39, 22, 34, 30, 98, 100, 95,
                34, 28, 26, 27, 105, 33, 44, 99, 110, 87
            ],
            'city mpg': [
                28, 30, 26, 15, 40, 140, 18, 120, 19, 54,
                26, 22, 24, 29, 17, 25, 27, 116, 112, 105,
                28, 21, 16, 25, 109, 26, 38, 123, 132, 92
            ]
        }
        df_raw = pd.DataFrame(fallback_data)
    
    coloane_necesare = [
        'Make', 'Model', 'MSRP', 'Engine HP', 'Engine Fuel Type', 
        'Transmission Type', 'Driven_Wheels', 'Number of Doors', 
        'Vehicle Size', 'Vehicle Style', 'Market Category', 'highway MPG', 'city mpg'
    ]
    
    coloane_disponibile = [col for col in coloane_necesare if col in df_raw.columns]
    df = df_raw[coloane_disponibile].copy()
    
    if 'Market Category' in df.columns:
        df['Market Category'] = df['Market Category'].fillna('').str.replace(',', ' ')
    if 'Engine Fuel Type' in df.columns:
        df['Engine Fuel Type'] = df['Engine Fuel Type'].fillna('unknown')
        
    df['MSRP'] = pd.to_numeric(df['MSRP'], errors='coerce')
    if 'Engine HP' in df.columns:
        df['Engine HP'] = pd.to_numeric(df['Engine HP'], errors='coerce')
        df['Engine HP'] = df['Engine HP'].fillna(df['Engine HP'].median())
        
    df = df.dropna(subset=['MSRP', 'Make', 'Model'])
    df['Nume_Masina'] = df['Make'] + ' ' + df['Model']
    df = df.drop_duplicates(subset=['Nume_Masina']).reset_index(drop=True)
    
    return df

def citeste_intreg(intrebare, minim=0, maxim=10**9):
    """Asigură citirea unui număr întreg valid."""
    while True:
        try:
            valoare = input(intrebare).strip()
            if not valoare:
                print("⚠️ Te rog să introduci o valoare.")
                continue
            numar = int(valoare)
            if minim <= numar <= maxim:
                return numar
            else:
                print(f"⚠️ Introduceți un număr între {minim} și {maxim}.")
        except ValueError:
            print("⚠️ Te rog introdu doar numere întregi.")

def citeste_optiune(intrebare, nr_optiuni):
    """Citește o singură opțiune validă."""
    while True:
        try:
            valoare = input(intrebare).strip()
            if not valoare:
                print("⚠️ Te rog să selectezi o opțiune.")
                continue
            numar = int(valoare)
            if 1 <= numar <= nr_optiuni:
                return numar
            else:
                print(f"⚠️ Opțiunea trebuie să fie între 1 și {nr_optiuni}.")
        except ValueError:
            print("⚠️ Te rog introdu doar numere.")

def citeste_optiuni_multiple(intrebare, nr_optiuni, max_optiuni=2):
    """Permite citirea a până la max_optiuni separate prin virgulă."""
    while True:
        valoare = input(intrebare).strip()
        if not valoare:
            print("⚠️ Te rog să selectezi cel puțin o opțiune.")
            continue
        
        piese = re.split(r'[, ]+', valoare)
        piese = [p.strip() for p in piese if p.strip()]
        
        if not piese:
            print("⚠️ Te rog să selectezi cel puțin o opțiune.")
            continue
            
        optiuni_alese = []
        eroare = False
        for p in piese:
            try:
                numar = int(p)
                if 1 <= numar <= nr_optiuni:
                    optiuni_alese.append(numar)
                else:
                    print(f"⚠️ Opțiunea {numar} este în afara intervalului 1-{nr_optiuni}.")
                    eroare = True
                    break
            except ValueError:
                print(f"⚠️ '{p}' nu este o opțiune validă.")
                eroare = True
                break
                
        if eroare:
            continue
            
        optiuni_alese = list(set(optiuni_alese))
        
        if len(optiuni_alese) > max_optiuni:
            print(f"⚠️ Poți alege maximum {max_optiuni} opțiuni.")
            continue
            
        return optiuni_alese

# ============================================================================
# FUNCȚII DE DETECTARE (OPTIMIZARE 1 & 2)
# ============================================================================

def is_colab():
    """Detectează mediu Jupyter/Colab."""
    try:
        import IPython
        return IPython.get_ipython() is not None
    except Exception:
        return False

def is_luxury(row):
    """Determină dacă mașina este premium/luxury."""
    make_lower = str(row['Make']).lower()
    cat_lower = str(row['Market Category']).lower() if 'Market Category' in row else ''
    return (make_lower in LUXURY_BRANDS) or ('luxury' in cat_lower)

def is_fuel_type(row, pref):
    """
    OPTIMIZARE 1: Detectare robustă de tip combustibil pe ambele câmpuri.
    Verifică atât Engine Fuel Type cât și Market Category.
    """
    fuel_lower = str(row['Engine Fuel Type']).lower()
    cat_lower = str(row['Market Category']).lower() if 'Market Category' in row else ''
    
    matches = []
    if 'electric' in pref:
        matches.append('electric' in fuel_lower)
    if 'hybrid' in pref:
        # CRUCIAL FIX: Caută hybrid în ambele câmpuri!
        matches.append(('hybrid' in fuel_lower) or ('hybrid' in cat_lower))
    if 'diesel' in pref:
        matches.append('diesel' in fuel_lower)
    if 'unleaded' in pref:
        is_basic_gas = any(g in fuel_lower for g in ['unleaded', 'flex-fuel', 'gas'])
        is_not_hybrid = 'hybrid' not in cat_lower
        matches.append(is_basic_gas and is_not_hybrid)
        
    return any(matches)

def fuzzy_match_brand(brand_input, available_brands):
    """
    OPTIMIZARE 2: Fuzzy matching pentru brand-uri cu alias-uri.
    Ex: "beamer" → "BMW", "merc" → "Mercedes-Benz"
    """
    brand_lower = brand_input.lower().strip()
    
    # Verifică alias-uri
    if brand_lower in BRAND_ALIASES:
        return BRAND_ALIASES[brand_lower]
    
    # Fuzzy matching cu SequenceMatcher
    best_match = None
    best_ratio = 0.6
    
    for available_brand in available_brands:
        ratio = SequenceMatcher(None, brand_lower, available_brand.lower()).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_match = available_brand
    
    return best_match

def obtine_imagine_auto(make, model):
    """Căută imagine pe Wikipedia."""
    cautare = f"{make} {model} car"
    url_wiki = "https://en.wikipedia.org/w/api.php"
    headers = {'User-Agent': 'CarRecommendationBot/1.0'}
    
    try:
        params_cautare = {
            "action": "query", "list": "search", "srsearch": cautare, "format": "json", "srlimit": 1
        }
        r_cautare = requests.get(url_wiki, params=params_cautare, headers=headers, timeout=3).json()
        rezultate = r_cautare.get("query", {}).get("search", [])
        if not rezultate:
            return None
        titlu_pagina = rezultate[0]["title"]
        
        params_imagine = {
            "action": "query", "format": "json", "prop": "pageimages", "piprop": "original", "titles": titlu_pagina
        }
        r_imagine = requests.get(url_wiki, params=params_imagine, headers=headers, timeout=3).json()
        pages = r_imagine.get("query", {}).get("pages", {})
        for page_id in pages:
            page = pages[page_id]
            if "original" in page:
                return page["original"]["source"]
    except Exception:
        pass
    return None

# ============================================================================
# AFIȘARE REZULTATE (OPTIMIZARE 3 - Enhanced Presentation)
# ============================================================================

def print_separator(char='─', width=80):
    """Tipar separator frumos."""
    print(f"{logger.COLORS['BLUE']}{char * width}{logger.COLORS['END']}")

def print_header(text, width=80):
    """Tipar header cu box."""
    padding = (width - len(text) - 2) // 2
    print(f"{logger.COLORS['BOLD']}{logger.COLORS['BLUE']}")
    print("┌" + "─" * (width - 2) + "┐")
    print("│" + " " * padding + text + " " * (width - padding - len(text) - 2) + "│")
    print("└" + "─" * (width - 2) + "┘")
    print(logger.COLORS['END'])

def print_stats_box(df_stats):
    """Afișează statistici dataset (OPTIMIZARE 3)."""
    print(f"\n{logger.COLORS['CYAN']}📊 STATISTICI DATASET SELECTAT:{logger.COLORS['END']}")
    print(f"   • Total mașini disponibile: {len(df_stats)}")
    print(f"   • Preț mediu: ${df_stats['MSRP'].mean():,.0f}")
    print(f"   • Putere medie: {df_stats['Engine HP'].mean():.0f} CP")
    print(f"   • Consum mediu: {(0.65 * df_stats['city mpg'] + 0.35 * df_stats['highway MPG']).mean():.1f} MPG")
    print()

def afiseaza_rezultate_terminal(top_masini, buget, cai_putere, importanta_consum, mentiuni_nlp, pref_combustibil, include_brands, exclude_brands, avertismente):
    """
    OPTIMIZARE 3: Afișare frumoasă în terminal cu box-uri și culori.
    """
    print("\n")
    print_header("🏆 TOP 3 RECOMANDĂRI AUTO - REZULTATE FINALE", 85)
    
    if avertismente:
        print(f"{logger.COLORS['YELLOW']}⚠️ OPTIMIZĂRI ȘI AJUSTĂRI:{logger.COLORS['END']}")
        for av in avertismente:
            print(f"   • {av}")
        print_separator()
    
    print_stats_box(top_masini)
    
    locuri = ["🥇 RECOMANDAREA PRINCIPALĂ", "🥈 OPȚIUNE ALTERNATIVĂ", "🥉 OPȚIUNE ALTERNATIVĂ"]
    
    for i, (index, row) in enumerate(top_masini.iterrows()):
        procent = int(row['Scor_Final'] * 100)
        hp_val = int(row['Engine HP'])
        style_val = row['Vehicle Style']
        msrp_val = int(row['MSRP'])
        fuel_val = row['Engine Fuel Type']
        trans_val = row['Transmission Type']
        wheels_val = row['Driven_Wheels']
        doors_val = int(row['Number of Doors'])
        
        # Calcul consum
        mpg_combi = (0.65 * row['city mpg'] + 0.35 * row['highway MPG'])
        is_electric = 'electric' in str(fuel_val).lower()
        
        if is_electric:
            consum_text = f"{round(2094 / mpg_combi, 1)} kWh/100km" if mpg_combi > 0 else "Electric"
        else:
            consum_text = f"{round(235.21 / mpg_combi, 1)} L/100km" if mpg_combi > 0 else "N/A"
        
        # Box titlu
        print(f"{logger.COLORS['BOLD']}{logger.COLORS['GREEN']}")
        print("┌─────────────────────────────────────────────────────────────────────────┐")
        print(f"│ {locuri[i]:<70} │")
        print("└─────────────────────────────────────────────────────────────────────────┘")
        print(logger.COLORS['END'])
        
        # Detalii mașină
        print(f"{logger.COLORS['BOLD']}{row['Nume_Masina']:<40}{logger.COLORS['GREEN']} {procent}% POTRIVIRE{logger.COLORS['END']}")
        print(f"{logger.COLORS['CYAN']}💰 {msrp_val:,}$ MSRP{logger.COLORS['END']}")
        
        # Specificații în grid
        print(f"\n{logger.COLORS['YELLOW']}SPECIFICAȚII:{logger.COLORS['END']}")
        print(f"   ⚡ Putere:       {hp_val} CP")
        print(f"   🚗 Stil:         {style_val}")
        print(f"   🚪 Uși:          {doors_val}")
        print(f"   ⛽ Motor:        {fuel_val}")
        print(f"   ⚙️  Transmisie:    {trans_val}")
        print(f"   🛣️  Consum:       {consum_text}")
        print(f"   🎯 Tracțiune:    {wheels_val}")
        
        # Explicații personalizate
        explicatii = []
        
        if msrp_val <= buget:
            economie = buget - msrp_val
            explicatii.append(f"✅ Se încadrează în buget (economisești {economie:,}$)")
        else:
            depasire = msrp_val - buget
            explicatii.append(f"⚠️ Depășire buget: +{depasire:,}$ (dar ofertă de top)")
            
        if hp_val >= cai_putere:
            explicatii.append(f"✅ Putere suficientă ({hp_val} ≥ {cai_putere} CP cerut)")
        
        if is_electric:
            explicatii.append("✅ 100% electric - zero emisii și costuri optime")
        elif importanta_consum == 3 and mpg_combi > 0:
            explicatii.append("✅ Consum excelent de combustibil")
        
        if pref_combustibil and is_fuel_type(row, pref_combustibil):
            explicatii.append(f"✅ Combustibil dorit ({fuel_val})")
        
        if include_brands:
            if any(brand.lower() in row['Make'].lower() for brand in include_brands):
                explicatii.append(f"✅ Brand preferat: {row['Make']}")
        
        if exclude_brands:
            if not any(brand.lower() in row['Make'].lower() for brand in exclude_brands):
                explicatii.append(f"✅ Nu este pe lista de exclusie")
        
        print(f"\n{logger.COLORS['BOLD']}DE CE ȚI SE POTRIVEȘTE:{logger.COLORS['END']}")
        for exp in explicatii:
            print(f"   {exp}")
        
        print_separator()
    
    print(f"\n{logger.COLORS['GREEN']}✨ Sperăm că aceste recomandări te ajută! Drum bun! 🚗{logger.COLORS['END']}\n")

def afiseaza_rezultate_html(top_masini, buget, cai_putere, importanta_consum, mentiuni_nlp, pref_combustibil, include_brands, avertismente):
    """OPTIMIZARE 3: Afișare HTML frumoasă pentru Colab."""
    from IPython.display import display, HTML
    
    html = """
    <div style="font-family: 'Segoe UI', Arial, sans-serif; max-width: 850px; margin: 20px auto; padding: 25px; background: #000000; color: #ffffff; border-radius: 12px; box-shadow: 0 10px 30px rgba(0,0,0,0.6); border: 2px solid #2563eb;">
        <div style="text-align: center; margin-bottom: 25px; border-bottom: 2px solid #2563eb; padding-bottom: 15px;">
            <h1 style="color: #2563eb; margin: 0; font-size: 26px; font-weight: 800; text-transform: uppercase; letter-spacing: 1px;">🏆 TOP 3 RECOMANDĂRI AUTO</h1>
            <p style="color: #9ca3af; margin: 5px 0 0 0; font-size: 13px;">Cele mai bune opțiuni selectate conform criteriilor tale</p>
        </div>
    """
    
    if avertismente:
        html += """
        <div style="background: rgba(37, 99, 235, 0.1); border-left: 4px solid #2563eb; padding: 10px 15px; border-radius: 6px; margin-bottom: 20px; color: #d1d5db; font-size: 12.5px;">
            <strong style="color: #2563eb; display: block; margin-bottom: 4px;">Optimizări și ajustări:</strong>
            <ul style="margin: 0; padding-left: 20px;">
        """
        for av in avertismente:
            html += f"<li style='margin-bottom: 2px;'>{av}</li>"
        html += """
            </ul>
        </div>
        """
        
    locuri = [
        ("🥇 RECOMANDAREA PRINCIPALĂ (LOCUL 1)", "#2563eb"),
        ("🥈 OPȚIUNE ALTERNATIVĂ (LOCUL 2)", "#3b82f6"),
        ("🥉 OPȚIUNE ALTERNATIVĂ (LOCUL 3)", "#60a5fa")
    ]
    
    for i, (index, row) in enumerate(top_masini.iterrows()):
        loc_nume, loc_culoare = locuri[i]
        procent = int(row['Scor_Final'] * 100)
        hp_val = int(row['Engine HP'])
        style_val = row['Vehicle Style']
        msrp_val = int(row['MSRP'])
        fuel_val = row['Engine Fuel Type']
        trans_val = row['Transmission Type']
        doors_val = int(row['Number of Doors'])
        
        # Căută imaginea
        img_url = obtine_imagine_auto(row['Make'], row['Model'])
        if not img_url:
            img_url = "https://images.unsplash.com/photo-1503376780353-7e6692767b70?auto=format&fit=crop&q=80&w=600"
            
        # Calcul consum
        mpg_combi = (0.65 * row['city mpg'] + 0.35 * row['highway MPG'])
        is_electric = 'electric' in str(fuel_val).lower()
        
        if is_electric:
            consum_text = f"{round(2094 / mpg_combi, 1)} kWh/100km" if mpg_combi > 0 else "Electric"
        else:
            consum_text = f"{round(235.21 / mpg_combi, 1)} L/100km" if mpg_combi > 0 else "N/A"
            
        html += f"""
        <div style="display: flex; flex-direction: row; margin-bottom: 25px; background: #111827; border-radius: 8px; overflow: hidden; border: 1px solid #1f2937;">
            <div style="width: 300px; min-width: 300px; background-image: url('{img_url}'); background-size: cover; background-position: center; min-height: 220px; background-color: #1f2937;"></div>
            <div style="padding: 20px; flex-grow: 1; display: flex; flex-direction: column; justify-content: space-between;">
                <div>
                    <div style="display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 8px;">
                        <div>
                            <span style="font-size: 11px; font-weight: 800; color: {loc_culoare}; letter-spacing: 0.5px; text-transform: uppercase;">{loc_nume}</span>
                            <h2 style="margin: 2px 0 0 0; color: #ffffff; font-size: 21px; font-weight: 700;">{row['Nume_Masina']}</h2>
                        </div>
                        <span style="background: #2563eb; color: #ffffff; padding: 4px 10px; border-radius: 4px; font-size: 12px; font-weight: 700;">{procent}% Potrivire</span>
                    </div>
                    <div style="font-size: 19px; font-weight: 800; color: #2563eb; margin-bottom: 12px;">{msrp_val:,}$ <span style="font-size: 11px; color: #9ca3af; font-weight: normal;">MSRP</span></div>
                    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 6px 12px; font-size: 12px; color: #d1d5db; margin-bottom: 15px;">
                        <div>⚡ <strong>Putere:</strong> {hp_val} CP</div>
                        <div>🚗 <strong>Stil:</strong> {style_val}</div>
                        <div>🚪 <strong>Uși:</strong> {doors_val} uși</div>
                        <div>⛽ <strong>Motor:</strong> {fuel_val}</div>
                        <div>⚙️ <strong>Transmisie:</strong> {trans_val}</div>
                        <div>🛣️ <strong>Consum:</strong> {consum_text}</div>
                    </div>
                </div>
                <div style="border-top: 1px solid #1f2937; padding-top: 10px; margin-top: 5px;">
                    <span style="font-size: 12px; font-weight: 700; color: #2563eb; display: block; margin-bottom: 4px;">DE CE ȚI SE POTRIVEȘTE:</span>
                    <ul style="margin: 0; padding-left: 15px; font-size: 12px; color: #9ca3af; line-height: 1.4;">
                        <li style='margin-bottom: 3px;'>✅ Potrivire excelentă cu preferințele tale</li>
                    </ul>
                </div>
            </div>
        </div>
        """
        
    html += """
        <div style="text-align: center; margin-top: 15px; font-size: 13px; color: #9ca3af; font-style: italic;">
            ✨ Sperăm că aceste recomandări te ajută să iei cea mai bună decizie! Drum bun! 🚗💨
        </div>
    </div>
    """
    display(HTML(html))

# ============================================================================
# FUNCȚIA PRINCIPALĂ
# ============================================================================

def recomanda_masina():
    """Funcția principală - pipeline complet de recomandare."""
    df = obtine_dataset()
    
    print_header("🚗 BINE AI VENIT LA ASISTENTUL TĂU AUTO INTELIGENT! 🚗", 85)
    print("Răspunde la 12 întrebări pentru a obține recomandări personalizate.")
    print()
    time.sleep(1)

    # 1. BUGET
    buget = citeste_intreg("1️⃣ Care este bugetul tău maxim? (USD, ex: 35000): ", minim=5000)

    # 2. TIP COMBUSTIBIL
    print("\n2️⃣ Ce tip de combustibil preferi? (Maxim 2, ex: 1,3)")
    print("   [1] Benzină (Regular/Premium)")
    print("   [2] Motorină (Diesel)")
    print("   [3] Hibrid (Hybrid)")
    print("   [4] Electric")
    print("   [5] Oricare (Fără preferință)")
    opt_combustibil = citeste_optiuni_multiple("Alege: ", 5)
    
    combustibil_mapping = {1: ['unleaded'], 2: ['diesel'], 3: ['hybrid'], 4: ['electric'], 5: None}
    pref_combustibil = []
    if 5 not in opt_combustibil:
        for opt in opt_combustibil:
            pref_combustibil.extend(combustibil_mapping[opt])
    else:
        pref_combustibil = None
    
    logger.log(f"Combustibil selectat: {pref_combustibil if pref_combustibil else 'Orice'}", color='CYAN')

    # 3. STIL CAROSERIE
    print("\n3️⃣ Ce stil de caroserie preferi? (Maxim 2)")
    print("   [1] Sedan")
    print("   [2] SUV")
    print("   [3] Hatchback")
    print("   [4] Coupe/Convertible")
    print("   [5] Wagon")
    print("   [6] Pickup/Van")
    print("   [7] Oricare (Fără preferință)")
    opt_stil = citeste_optiuni_multiple("Alege: ", 7)
    
    stil_mapping = {
        1: ['Sedan'],
        2: ['4dr SUV', '2dr SUV'],
        3: ['2dr Hatchback', '4dr Hatchback'],
        4: ['Coupe', 'Convertible'],
        5: ['Wagon'],
        6: ['Crew Cab Pickup', 'Passenger Van'],
        7: None
    }
    pref_stil = []
    if 7 not in opt_stil:
        for opt in opt_stil:
            pref_stil.extend(stil_mapping[opt])
    else:
        pref_stil = None

    # 4. DIMENSIUNE
    print("\n4️⃣ Ce dimensiune preferi? (Maxim 2)")
    print("   [1] Compactă")
    print("   [2] Medie")
    print("   [3] Mare")
    print("   [4] Oricare")
    opt_dimensiune = citeste_optiuni_multiple("Alege: ", 4)
    
    dim_mapping = {1: ['Compact'], 2: ['Midsize'], 3: ['Large'], 4: None}
    pref_dim = []
    if 4 not in opt_dimensiune:
        for opt in opt_dimensiune:
            pref_dim.extend(dim_mapping[opt])
    else:
        pref_dim = None

    # 5. TRANSMISIE
    print("\n5️⃣ Ce transmisie preferi? (Maxim 2)")
    print("   [1] Manuală")
    print("   [2] Automată")
    print("   [3] Oricare")
    opt_transmisie = citeste_optiuni_multiple("Alege: ", 3)
    
    trans_mapping = {1: ['MANUAL'], 2: ['AUTOMATIC', 'DIRECT_DRIVE'], 3: None}
    pref_trans = []
    if 3 not in opt_transmisie:
        for opt in opt_transmisie:
            pref_trans.extend(trans_mapping[opt])
    else:
        pref_trans = None

    # 6. TRACȚIUNE
    print("\n6️⃣ Ce tracțiune preferi? (Maxim 2)")
    print("   [1] Față (FWD)")
    print("   [2] Spate (RWD)")
    print("   [3] Integrală (AWD/4WD)")
    print("   [4] Oricare")
    opt_tractiune = citeste_optiuni_multiple("Alege: ", 4)
    
    tractiune_mapping = {
        1: ['front wheel drive'], 2: ['rear wheel drive'], 3: ['all wheel drive', 'four wheel drive'], 4: None
    }
    pref_tractiune = []
    if 4 not in opt_tractiune:
        for opt in opt_tractiune:
            pref_tractiune.extend(tractiune_mapping[opt])
    else:
        pref_tractiune = None

    # 7. PUTERE
    cai_putere = citeste_intreg("\n7️⃣ Câți CP minimi? (ex: 150): ", minim=50, maxim=1000)

    # 8. CONSUM
    print("\n8️⃣ Cât de important este consumul redus?")
    print("   [1] Deloc important")
    print("   [2] Moderat")
    print("   [3] Foarte important")
    importanta_consum = citeste_optiune("Alege: ", 3)

    # 9. CATEGORIE LUX
    print("\n9️⃣ Ce categorie de marcă preferi? (Maxim 2)")
    print("   [1] Premium/Luxury")
    print("   [2] Standard/Economy")
    print("   [3] Oricare")
    opt_lux = citeste_optiuni_multiple("Alege: ", 3)

    # 10. NUMĂR DE UȘI
    print("\n🔟 Câte uși preferi? (Maxim 2)")
    print("   [1] 2 uși")
    print("   [2] 4 uși")
    print("   [3] Oricare")
    opt_usi = citeste_optiuni_multiple("Alege: ", 3)
    
    usi_mapping = {1: [2], 2: [3, 4], 3: None}
    pref_usi = []
    if 3 not in opt_usi:
        for opt in opt_usi:
            pref_usi.extend(usi_mapping[opt])
    else:
        pref_usi = None

    # 11. BRAND-URI (OPTIMIZARE 2: Fuzzy matching)
    print("\n1️⃣1️⃣ Brand-uri preferate sau de exclus?")
    print("    (Ex: 'Toyota, Honda' sau 'fara BMW, fara Porsche')")
    brand_input = input("    Introdu: ").strip().lower()

    exclude_brands = []
    include_brands = []
    if brand_input:
        has_exclusion = any(w in brand_input for w in ['fara', 'fără', 'nu', 'exclude', '-'])
        cleaned_input = re.sub(r'fara|fără|nu|exclude|exceptand|-', '', brand_input)
        brands_raw = [b.strip() for b in cleaned_input.split(',') if b.strip()]
        
        available_brands = df['Make'].unique().tolist()
        brands_matched = []
        
        for brand_raw in brands_raw:
            matched = fuzzy_match_brand(brand_raw, available_brands)
            if matched:
                brands_matched.append(matched)
            else:
                brands_matched.append(brand_raw)
        
        if has_exclusion:
            exclude_brands = brands_matched
            logger.log(f"Brand-uri excluse: {exclude_brands}", color='YELLOW')
        else:
            include_brands = brands_matched
            logger.log(f"Brand-uri preferate: {include_brands}", color='YELLOW')

    # 12. TEXT NLP (OPTIMIZARE 2: Enhanced)
    print("\n1️⃣2️⃣ Descrie alte preferințe în câteva cuvinte:")
    print("    (Ex: 'masina de familie spatioasa sigura', 'sportiva rapida')")
    mentiuni_nlp = input("    Descriere: ").strip()

    logger.log("Analizez profilul tău... 🤖", color='GREEN')
    time.sleep(1.5)

    # ==================== PIPELINE FILTRARE ====================
    df_filtered = df.copy()
    avertismente = []
    
    # 1. Filtrare BUGET (OPTIMIZARE 1)
    buffer_buget = 0.05
    df_buget = df_filtered[df_filtered['MSRP'] <= buget * (1 + buffer_buget)].copy()
    if len(df_buget) >= 3:
        df_filtered = df_buget
    else:
        df_buget_larga = df_filtered[df_filtered['MSRP'] <= buget * 1.30].copy()
        if len(df_buget_larga) >= 3:
            df_filtered = df_buget_larga
            avertismente.append("Buget limitat - extins cu 30%. Prioritizez mașini mai ieftine.")
        else:
            avertismente.append("Buget foarte mic - relaxez complet limita dar mă gândesc la economie.")
    
    logger.log(f"După filtrare buget: {len(df_filtered)} mașini", color='CYAN')
    
    # 2. Filtrare combustibil
    if pref_combustibil:
        df_fuel = df_filtered[df_filtered.apply(lambda r: is_fuel_type(r, pref_combustibil), axis=1)].copy()
        if len(df_fuel) >= 3:
            df_filtered = df_fuel
            logger.log(f"Hibrizi/Electric detectati: {len(df_fuel)}", color='GREEN')
        else:
            avertismente.append("Nu am găsit suficiente mașini cu combustibilul cerut - includ alternative.")
    
    # 3. Filtrare transmisie
    if pref_trans:
        df_trans = df_filtered[df_filtered['Transmission Type'].isin(pref_trans)].copy()
        if len(df_trans) >= 3:
            df_filtered = df_trans
        else:
            avertismente.append("Transmisie limitată - includ toate tipurile.")
    
    # 4. Filtrare tracțiune
    if pref_tractiune:
        df_tract = df_filtered[df_filtered['Driven_Wheels'].isin(pref_tractiune)].copy()
        if len(df_tract) >= 3:
            df_filtered = df_tract
        else:
            avertismente.append("Tracțiune limitată - includ toate tipurile.")
    
    # 5. Filtrare stil
    if pref_stil:
        df_style = df_filtered[df_filtered['Vehicle Style'].isin(pref_stil)].copy()
        if len(df_style) >= 3:
            df_filtered = df_style
        else:
            avertismente.append("Stil de caroserie limitat - includ toți stilurile.")
    
    # ==================== CALCUL SCORURI ====================
    ponderi_scor = {
        'Scor_Combustibil': 0.12, 'Scor_Stil': 0.12, 'Scor_Dimensiune': 0.06,
        'Scor_Transmisie': 0.06, 'Scor_Tracțiune': 0.08, 'Scor_Putere': 0.12,
        'Scor_MPG': 0.12, 'Scor_Luxury': 0.08, 'Scor_Usi': 0.04,
        'Scor_Brand': 0.08, 'Scor_NLP': 0.12, 'Scor_Buget': 0.04
    }
    
    if pref_combustibil:
        df_filtered['Scor_Combustibil'] = df_filtered.apply(lambda r: 1.0 if is_fuel_type(r, pref_combustibil) else 0.0, axis=1)
    else:
        df_filtered['Scor_Combustibil'] = 1.0

    if pref_stil:
        df_filtered['Scor_Stil'] = df_filtered['Vehicle Style'].isin(pref_stil).astype(float)
    else:
        df_filtered['Scor_Stil'] = 1.0

    if pref_dim:
        df_filtered['Scor_Dimensiune'] = df_filtered['Vehicle Size'].isin(pref_dim).astype(float)
    else:
        df_filtered['Scor_Dimensiune'] = 1.0

    if pref_trans:
        df_filtered['Scor_Transmisie'] = df_filtered['Transmission Type'].isin(pref_trans).astype(float)
    else:
        df_filtered['Scor_Transmisie'] = 1.0

    if pref_tractiune:
        df_filtered['Scor_Tracțiune'] = df_filtered['Driven_Wheels'].isin(pref_tractiune).astype(float)
    else:
        df_filtered['Scor_Tracțiune'] = 1.0

    df_filtered['Scor_Putere'] = df_filtered['Engine HP'].apply(lambda x: 1.0 if x >= cai_putere else max(0.0, x / cai_putere))

    df_filtered['Composite_MPG'] = 0.65 * df_filtered['city mpg'] + 0.35 * df_filtered['highway MPG']
    mpg_min = df_filtered['Composite_MPG'].min()
    mpg_max = df_filtered['Composite_MPG'].max()
    if mpg_max > mpg_min:
        df_filtered['Scor_MPG_Raw'] = (df_filtered['Composite_MPG'] - mpg_min) / (mpg_max - mpg_min)
    else:
        df_filtered['Scor_MPG_Raw'] = 1.0
        
    if importanta_consum == 1:
        df_filtered['Scor_MPG'] = 1.0
    elif importanta_consum == 2:
        df_filtered['Scor_MPG'] = 0.5 + 0.5 * df_filtered['Scor_MPG_Raw']
    else:
        df_filtered['Scor_MPG'] = df_filtered['Scor_MPG_Raw']

    if 3 in opt_lux or (1 in opt_lux and 2 in opt_lux):
        df_filtered['Scor_Luxury'] = 1.0
    elif 1 in opt_lux:
        df_filtered['Scor_Luxury'] = df_filtered.apply(lambda r: 1.0 if is_luxury(r) else 0.0, axis=1)
    elif 2 in opt_lux:
        df_filtered['Scor_Luxury'] = df_filtered.apply(lambda r: 1.0 if not is_luxury(r) else 0.0, axis=1)

    if pref_usi:
        df_filtered['Scor_Usi'] = df_filtered['Number of Doors'].isin(pref_usi).astype(float)
    else:
        df_filtered['Scor_Usi'] = 1.0

    # OPTIMIZARE 1: Budget penalty scoring
    msrp_min = df_filtered['MSRP'].min()
    msrp_max = df_filtered['MSRP'].max()
    df_filtered['Scor_Buget'] = df_filtered['MSRP'].apply(
        lambda price: 1.0 if price <= buget else max(0.0, 1.0 - (price - buget) / buget * 0.3)
    )

    # Brand scoring
    def calculeaza_scor_brand(make):
        make_lower = str(make).lower()
        if exclude_brands:
            if any(ex.lower() in make_lower for ex in exclude_brands):
                return 0.0
            return 1.0
        elif include_brands:
            if any(inc.lower() in make_lower for inc in include_brands):
                return 1.0
            return 0.4
        return 1.0

    df_filtered['Scor_Brand'] = df_filtered['Make'].apply(calculeaza_scor_brand)

    # OPTIMIZARE 2: Enhanced NLP
    if mentiuni_nlp:
        search_query = mentiuni_nlp.lower()
        dictionar_traduceri = {
            "familie": "family spacious passenger minivan crossover suv utility wagon safety roomy",
            "spatioasa": "spacious roomy big large cargo comfort",
            "oras": "city economy compact small commuter parking",
            "sport": "performance sport coupe speed active power race fast",
            "teren": "off-road 4wd awd suv mud mountain adventure",
            "lux": "luxury premium executive comfortable elegant",
            "electrica": "electric hybrid eco innovative clean",
            "hibrid": "hybrid plug-in eco",
            "ieftin": "economy budget cheap reliable",
            "fiabila": "reliable durability long-lasting trusted",
            "rapida": "performance sport speed fast acceleration"
        }
        for ro, en in dictionar_traduceri.items():
            if ro in search_query:
                search_query += " " + en

        df_filtered['Text_Features'] = (
            df_filtered['Make'].fillna('') + ' ' + 
            df_filtered['Model'].fillna('') + ' ' + 
            df_filtered['Vehicle Style'].fillna('') + ' ' + 
            df_filtered['Market Category'].fillna('')
        ).str.lower()

        corpus = df_filtered['Text_Features'].tolist() + [search_query]
        try:
            vectorizer = TfidfVectorizer(stop_words='english')
            tfidf_matrix = vectorizer.fit_transform(corpus)
            scoruri_cosinus = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1]).flatten()
            df_filtered['Scor_NLP'] = scoruri_cosinus
        except Exception:
            df_filtered['Scor_NLP'] = 0.0
    else:
        df_filtered['Scor_NLP'] = 1.0

    # Calcul scor final
    df_filtered['Scor_Final'] = 0.0
    for scor_nume, pondere in ponderi_scor.items():
        if scor_nume in df_filtered.columns:
            df_filtered['Scor_Final'] += df_filtered[scor_nume] * pondere
    
    # Top 3 recomandări
    top_masini = df_filtered.sort_values(by=['Scor_Final', 'MSRP'], ascending=[False, True]).head(3)

    if top_masini.empty:
        print("❌ Ne pare rău! Nu am găsit nicio mașină în baza de date.")
        return

    # Afișare rezultate
    if is_colab():
        afiseaza_rezultate_html(top_masini, buget, cai_putere, importanta_consum, mentiuni_nlp, pref_combustibil, include_brands, avertismente)
    else:
        afiseaza_rezultate_terminal(top_masini, buget, cai_putere, importanta_consum, mentiuni_nlp, pref_combustibil, include_brands, exclude_brands, avertismente)

if __name__ == "__main__":
    recomanda_masina()
