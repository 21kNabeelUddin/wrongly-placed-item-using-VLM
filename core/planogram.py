import re

class PlanogramParser:
    """
    Parses a text-based planogram into a structured dictionary of rules.
    Example input:
    Row 1: Coca-Cola cans only.
    Row 2: Coca-Cola plastic bottles only.
    Row 3: Water bottles only.
    """
    
    def __init__(self, planogram_text):
        self.text = planogram_text
        self.rules = []

    def parse(self):
        """
        Parses the text and returns a list of dictionaries, one for each row.
        Each dictionary contains 'row_id' and 'allowed_classes'.
        """
        lines = self.text.strip().split('\n')
        for line in lines:
            line = line.strip()
            if not line:
                continue
                
            # Regex to match "1. [items]" or "Row X: [items]" or "Row X should have [items]"
            match = re.match(r"(?:Row\s*(\d+)|(\d+))\s*[:.\-]\s*(?:should\s*have\s*)?(.*)", line, re.IGNORECASE)
            if match:
                row_id = int(match.group(1) if match.group(1) else match.group(2))
                content = match.group(3).lower()
                
                # Further clean content to remove "row X" if it repeats inside the content
                content = re.sub(rf"row\s*{row_id}\s*", "", content, flags=re.IGNORECASE)
                
                # Removing common filler words
                clean_content = content
                for word in ["only", "bottles", "cans", "bags", "packages", "items", "products", "should", "have", "row"]:
                    clean_content = clean_content.replace(word, " ")
                
                clean_content = re.sub(r'\s+', ' ', clean_content).strip()
                clean_content = clean_content.replace(".", "").strip()
                
                # For now, we split by comma or 'and' if multiple classes are listed
                allowed_classes = []
                for c in re.split(r',|and', clean_content):
                    c = c.strip()
                    if c:
                        # Basic plural removal
                        if c.endswith('s') and len(c) > 3:
                            c = c[:-1]
                        allowed_classes.append(c)
                
                self.rules.append({
                    "row_id": row_id,
                    "allowed_classes": allowed_classes
                })
        
        # Sort rules by row_id to ensure spatial consistency
        self.rules.sort(key=lambda x: x['row_id'])
        return self.rules

if __name__ == "__main__":
    # Quick test for the user's specific requirement
    test_text = """
    1. row 1 should have pepsi bottles and pepsi cans 
    2. row 2 should have lays drink and lays chips 
    3. row 3 should have lays chips 
    4. row 4 should have doritoes, cheetos, pretzels and popcorn
    """
    parser = PlanogramParser(test_text)
    rules = parser.parse()
    print("Parsed Rules:")
    for rule in rules:
        print(rule)
