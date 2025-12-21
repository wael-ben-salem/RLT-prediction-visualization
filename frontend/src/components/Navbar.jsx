import React, { useState } from 'react';
import { useNavigate, useLocation } from 'react-router-dom';
import {
  AppBar,
  Toolbar,
  IconButton,
  Typography,
  Box,
  Breadcrumbs,
  Link,
  Chip,
  Avatar,
  Menu,
  MenuItem,
  Tooltip,
  Badge,
} from '@mui/material';
import {
  Menu as MenuIcon,
  Home as HomeIcon,
  Folder as FolderIcon,
  Settings as SettingsIcon,
  Notifications as NotificationsIcon,
  AccountCircle as AccountCircleIcon,
  CloudUpload as CloudUploadIcon,
  DataObject as DataObjectIcon,
  ModelTraining as ModelTrainingIcon,
  Compare as CompareIcon,
  BarChart as BarChartIcon,
} from '@mui/icons-material';
import { formatDate } from '../utils/formatters';

const Navbar = ({ onMenuClick, currentSession }) => {
  const navigate = useNavigate();
  const location = useLocation();
  const [anchorEl, setAnchorEl] = useState(null);
  const [notificationsAnchor, setNotificationsAnchor] = useState(null);

  // Navigation items
  const navItems = [
    { path: '/', label: 'Dashboard', icon: <HomeIcon /> },
    { path: '/upload', label: 'Upload', icon: <CloudUploadIcon /> },
    { path: '/sessions', label: 'Sessions', icon: <FolderIcon /> },
  ];

  // Breadcrumbs
  const getBreadcrumbs = () => {
    const pathnames = location.pathname.split('/').filter((x) => x);
    
    const breadcrumbs = [
      <Link
        key="home"
        underline="hover"
        color="inherit"
        href="/"
        onClick={(e) => {
          e.preventDefault();
          navigate('/');
        }}
        sx={{ display: 'flex', alignItems: 'center' }}
      >
        <HomeIcon sx={{ mr: 0.5, fontSize: 16 }} />
        Dashboard
      </Link>,
    ];

    pathnames.forEach((value, index) => {
      const last = index === pathnames.length - 1;
      const to = `/${pathnames.slice(0, index + 1).join('/')}`;
      let label = value;

      // Format labels
      if (value === 'upload') label = 'Upload Dataset';
      else if (value === 'prepare') label = 'Data Preparation';
      else if (value === 'train') label = 'Model Training';
      else if (value === 'compare') label = 'Model Comparison';
      else if (value === 'visualize') label = 'Visualizations';
      else if (value === 'sessions') label = 'Sessions';

      if (last) {
        breadcrumbs.push(
          <Typography key={to} color="text.primary" sx={{ display: 'flex', alignItems: 'center' }}>
            {label}
          </Typography>
        );
      } else {
        breadcrumbs.push(
          <Link
            key={to}
            underline="hover"
            color="inherit"
            href={to}
            onClick={(e) => {
              e.preventDefault();
              navigate(to);
            }}
          >
            {label}
          </Link>
        );
      }
    });

    return breadcrumbs;
  };

  const handleProfileMenuOpen = (event) => {
    setAnchorEl(event.currentTarget);
  };

  const handleProfileMenuClose = () => {
    setAnchorEl(null);
  };

  const handleNotificationsOpen = (event) => {
    setNotificationsAnchor(event.currentTarget);
  };

  const handleNotificationsClose = () => {
    setNotificationsAnchor(null);
  };

  const handleLogout = () => {
    // Logique de déconnexion
    handleProfileMenuClose();
  };

  const notifications = [
    { id: 1, message: 'Dataset uploaded successfully', time: '5 min ago', read: false },
    { id: 2, message: 'RLT training completed', time: '1 hour ago', read: true },
    { id: 3, message: 'New session created', time: '2 hours ago', read: true },
  ];

  const unreadCount = notifications.filter(n => !n.read).length;

  return (
    <AppBar 
      position="sticky" 
      elevation={1}
      sx={{ 
        backgroundColor: 'white', 
        color: 'text.primary',
        borderBottom: '1px solid',
        borderColor: 'divider',
      }}
    >
      <Toolbar sx={{ justifyContent: 'space-between' }}>
        {/* Left side - Menu and Breadcrumbs */}
        <Box sx={{ display: 'flex', alignItems: 'center' }}>
          <IconButton
            color="inherit"
            aria-label="open drawer"
            onClick={onMenuClick}
            edge="start"
            sx={{ mr: 2 }}
          >
            <MenuIcon />
          </IconButton>

          <Breadcrumbs aria-label="breadcrumb" sx={{ display: { xs: 'none', sm: 'flex' } }}>
            {getBreadcrumbs()}
          </Breadcrumbs>
        </Box>

        {/* Center - Current session info */}
        {currentSession && (
          <Box sx={{ display: { xs: 'none', md: 'flex' }, alignItems: 'center', gap: 2 }}>
            <Chip
              icon={<FolderIcon />}
              label={currentSession.dataset_name || 'Session'}
              color="primary"
              variant="outlined"
              size="small"
            />
            <Typography variant="body2" color="text.secondary" noWrap>
              {currentSession.problem_type && (
                <Chip
                  label={currentSession.problem_type === 'regression' ? 'Régression' : 'Classification'}
                  size="small"
                  sx={{ ml: 1 }}
                />
              )}
            </Typography>
          </Box>
        )}

        {/* Right side - Actions */}
        <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
          {/* Notifications */}
          <Tooltip title="Notifications">
            <IconButton
              size="large"
              aria-label="show notifications"
              color="inherit"
              onClick={handleNotificationsOpen}
            >
              <Badge badgeContent={unreadCount} color="error">
                <NotificationsIcon />
              </Badge>
            </IconButton>
          </Tooltip>

          {/* Profile menu */}
          <Tooltip title="Account settings">
            <IconButton
              size="large"
              edge="end"
              aria-label="account of current user"
              aria-haspopup="true"
              onClick={handleProfileMenuOpen}
              color="inherit"
            >
              <Avatar sx={{ width: 32, height: 32, bgcolor: 'primary.main' }}>
                <AccountCircleIcon />
              </Avatar>
            </IconButton>
          </Tooltip>
        </Box>
      </Toolbar>

      {/* Notifications Menu */}
      <Menu
        anchorEl={notificationsAnchor}
        open={Boolean(notificationsAnchor)}
        onClose={handleNotificationsClose}
        PaperProps={{
          sx: { width: 320, maxHeight: 400 },
        }}
      >
        <Typography sx={{ p: 2, fontWeight: 600, borderBottom: 1, borderColor: 'divider' }}>
          Notifications
        </Typography>
        {notifications.map((notification) => (
          <MenuItem key={notification.id} onClick={handleNotificationsClose}>
            <Box sx={{ width: '100%' }}>
              <Typography variant="body2" color="text.primary">
                {notification.message}
              </Typography>
              <Typography variant="caption" color="text.secondary">
                {notification.time}
              </Typography>
            </Box>
            {!notification.read && (
              <Box sx={{ ml: 2, width: 8, height: 8, borderRadius: '50%', bgcolor: 'primary.main' }} />
            )}
          </MenuItem>
        ))}
      </Menu>

      {/* Profile Menu */}
      <Menu
        anchorEl={anchorEl}
        open={Boolean(anchorEl)}
        onClose={handleProfileMenuClose}
        transformOrigin={{ horizontal: 'right', vertical: 'top' }}
        anchorOrigin={{ horizontal: 'right', vertical: 'bottom' }}
      >
        <MenuItem onClick={handleProfileMenuClose}>
          <AccountCircleIcon sx={{ mr: 1 }} />
          Profile
        </MenuItem>
        <MenuItem onClick={handleProfileMenuClose}>
          <SettingsIcon sx={{ mr: 1 }} />
          Settings
        </MenuItem>
        <MenuItem onClick={handleLogout} sx={{ color: 'error.main' }}>
          Logout
        </MenuItem>
      </Menu>
    </AppBar>
  );
};

export default Navbar;