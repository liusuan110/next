"""Keep independent visual observations when another discovery row needs repair."""

from copy import deepcopy

from .electrical import CATALOG
from .tool_loop_opening import OpeningSchemaError


def _normalize_row(inventory, raw):
    if not isinstance(raw, dict):
        raise OpeningSchemaError('each observation must be an object')
    row, changes = deepcopy(raw), []
    alias = inventory.aliases.get(row.get('id'))
    if alias in inventory.leads and 'external' not in row:
        row['external'] = inventory.leads[alias]
    contacts = row.get('contacts', {})
    if not isinstance(contacts, dict):
        row.pop('contacts', None)
        return row, ['invalid contacts withheld; visible body retained']
    contacts = dict(contacts)
    known_terminals = set(inventory.leads.values())
    if row.get('category') == 'wire':
        terminals = {value for value in contacts.values() if isinstance(value, str) and value in known_terminals}
        if len(terminals) > 1 or (terminals and row.get('external') not in (None, *terminals)):
            raise OpeningSchemaError('conflicting external terminals; identify one public lead or omit external')
        if terminals:
            terminal, = terminals
            row['external'] = terminal
            contacts = {pin: hole for pin, hole in contacts.items() if hole != terminal}
            changes.append('explicit public terminal moved from contacts to external')
        canonical = (inventory.lead_owner(row.get('id'), 'wire', row['external'])
                     if 'external' in row else row.get('id'))
        if (canonical in inventory.leads and set(contacts) == {'1'} and isinstance(contacts['1'], str)
                and contacts['1'] in inventory.state.images.board):
            contacts = {'2': contacts['1']}
            changes.append('sole public lead board endpoint normalized to pin 2')
    else:
        canonical = row.get('id')
    roles = ('2',) if canonical in inventory.leads else CATALOG.get(row.get('category'), ())
    valid = {}
    for pin, value in contacts.items():
        if pin in roles and isinstance(value, str) and value in inventory.state.images.board:
            valid[pin] = value
        else:
            changes.append(f'contact {pin}={value!r} withheld; allowed pins {list(roles)}, '
                           'values must be calibrated board holes; omit unknown contacts')
    if 'contacts' in row:
        row['contacts'] = valid
    return row, changes


def _attach_region(inventory, ident, region):
    """Retain same-ID observations across cameras; never silently replace a competing box."""
    image = region['image_id']
    anchor = inventory.anchors[ident]
    prior = anchor if image == anchor['image_id'] else inventory.matches.get((ident, image))
    if prior and prior['rect_native'] != region['rect_native']:
        raise OpeningSchemaError(f'{ident}/{image}: competing boxes; retained previous observation, '
                                 'confirm the same physical body during matching')
    if image != anchor['image_id']:
        inventory.matches[ident, image] = region


def register_observations(inventory, value, *, retain=False, allowed_images=None):
    if not isinstance(value, dict) or set(value) - {'objects', 'contacts'} or not isinstance(value.get('objects'), list):
        raise OpeningSchemaError('expected an objects array; category must be one of ' + ', '.join(sorted(CATALOG)))
    if value.get('contacts') not in (None, {}):
        raise OpeningSchemaError('contacts belong to individual objects, not the inventory')
    if not retain:
        inventory.instances.clear()
        inventory.anchors.clear()
        inventory.matches.clear()
        inventory.aliases.clear()
        inventory.initial_contact_disputes.clear()
    errors, normalized = [], []
    for index, raw in enumerate(value['objects']):
        try:
            row, changes = _normalize_row(inventory, raw)
            # Use the existing strict row validator without committing or modifying state.
            single = type(inventory)(inventory.state, inventory.originals, inventory.records, inventory.config)
            single.discover({'objects': [row]})
            ident, obj = next(iter(single.instances.items()))
            region = single.anchors[ident]
            if allowed_images is not None and region['image_id'] not in allowed_images:
                raise OpeningSchemaError(f"{region['image_id']} was not offered for this discovery request; "
                                         f'allowed images: {", ".join(sorted(allowed_images))}')
            original = row['id']
            existing_alias = inventory.aliases.get(original)
            if existing_alias is not None and existing_alias != ident:
                raise OpeningSchemaError(f'{original}: incompatible public lead identity')
            if original != ident and original in inventory.instances:
                binding_errors = inventory.bind_leads([{'id': original, 'external': row['external']}])
                if binding_errors:
                    raise OpeningSchemaError('; '.join(binding_errors))
            if any(owner != ident and other['image_id'] == region['image_id']
                   and other['rect_native'] == region['rect_native'] for owner, other in inventory.observed()):
                raise OpeningSchemaError(f'{ident}: same body box is already registered under another ID; '
                                         'confirm identity during matching instead of counting it twice')
            if ident in inventory.instances:
                if inventory.instances[ident]['category'] != obj['category']:
                    raise OpeningSchemaError(f'{ident}: category differs across observations')
                _attach_region(inventory, ident, region)
                # Contradictory endpoint guesses are unresolved, not a reason to erase bodies.
                prior = inventory.instances[ident]
                for pin in obj['pins']:
                    old = next(p for p in prior['pins'] if p['label'] == pin['label'])
                    key = ident, pin['label']
                    if key in inventory.initial_contact_disputes:
                        old.update(hole=None, connection_state='unknown')
                    elif old.get('hole') and pin.get('hole') and old['hole'] != pin['hole']:
                        changes.append(f"{ident}.{pin['label']}: conflicting initial holes retained as unknown")
                        inventory.initial_contact_disputes.add(key)
                        old.update(hole=None, connection_state='unknown')
                    elif old.get('hole') is None and pin.get('hole'):
                        old.update(pin)
            else:
                inventory.instances[ident] = obj
                inventory.anchors[ident] = region
            inventory.aliases.update(single.aliases)
            if changes:
                normalized.append({'row': index, 'object_id': ident, 'changes': changes})
        except (ValueError, TypeError, KeyError) as exc:
            errors.append({'row': index, 'object_id': raw.get('id') if isinstance(raw, dict) else None,
                           'error': str(exc), 'allowed_categories': sorted(CATALOG)})
    inventory.discovery_issues = errors
    inventory.discovery_normalizations.extend(normalized)
    return errors, normalized


def merge_observations(inventory, merges, *, corroborated=None):
    """Apply explicit model-confirmed cross-view identity merges before S0 is frozen."""
    if not isinstance(merges, dict):
        return ['merge_ids must map an observed duplicate ID to the retained ID']
    errors = []
    for old, new in merges.items():
        if not isinstance(new, str) or old == new or old not in inventory.instances or new not in inventory.instances:
            errors.append(f'{old}/{new}: merge needs two distinct registered IDs')
            continue
        if old in inventory.given or new in inventory.given:
            errors.append(f'{old}/{new}: public leads use explicit terminal bindings, not merges')
            continue
        source, target = inventory.instances[old], inventory.instances[new]
        if source['category'] != target['category']:
            errors.append(f'{old}/{new}: different categories cannot be merged')
            continue
        if corroborated is not None and frozenset((old, new)) not in corroborated:
            errors.append(f'{old}/{new}: merge requires corroborated body and surface matches in two views')
            continue
        observed = dict((region['image_id'], region) for ident, region in inventory.observed() if ident == new)
        additions = [region for ident, region in inventory.observed() if ident == old]
        if corroborated is None and any(region['image_id'] in observed and observed[region['image_id']]['rect_native'] != region['rect_native']
               for region in additions):
            errors.append(f'{old}/{new}: separate regions in the same camera; merge requires a new identity review')
            continue
        for region in additions:
            if region['image_id'] not in observed:
                _attach_region(inventory, new, region)
        archived = {}
        if corroborated is not None:
            for name in ('surfaces', 'automatic_surfaces'):
                mapping = getattr(inventory, name)
                prior = {image: mapping.pop((old, image)) for owner, image in list(mapping) if owner == old}
                archived[name] = prior
                for image, row in prior.items():
                    if image not in observed:
                        mapping[new, image] = row
        for pin in target['pins']:
            other = next(p for p in source['pins'] if p['label'] == pin['label'])
            if pin.get('hole') != other.get('hole'):
                pin.update(hole=None, connection_state='unknown')
                inventory.initial_contact_disputes.add((new, pin['label']))
        inventory.instances.pop(old)
        inventory.anchors.pop(old)
        for pair in list(inventory.matches):
            if pair[0] == old:
                inventory.matches.pop(pair)
        inventory.aliases = {key: new if value == old else value for key, value in inventory.aliases.items()}
        inventory.aliases[old] = new
        inventory.identity_merges.append({'from': old, 'to': new, 'basis': 'model_confirmed_cross_view_identity',
                                          **({'prior_regions': additions, **archived} if corroborated is not None else {})})
    return errors
